"""The demo page: one self-contained HTML file with a player and annotated stills per scene."""

from __future__ import annotations

import base64
import json
import re
from html import escape
from pathlib import Path
from typing import Any

from . import termshow

PLAYER = Path(__file__).parent / "player"

PAGE_CSS = """
:root { color-scheme: light; }
body {
  margin: 0; background: #f6f6f8; color: #1f2328;
  font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif;
}
main, header { max-width: 1240px; margin: 0 auto; padding: 0 24px; }
header { padding-top: 28px; padding-bottom: 8px; }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 20px; margin: 44px 0 6px; padding-top: 18px; border-top: 1px solid #d8d8de; }
.meta { color: #59636e; font-size: 13px; margin: 0 0 14px; }
.summary, .note { max-width: 860px; }
nav ol { margin: 8px 0 0; padding-left: 22px; }
nav a { color: #0b57d0; text-decoration: none; }
code, kbd { font: 12.5px/1 "JetBrains Mono", "SF Mono", Menlo, Consolas, monospace; }
code { background: #ebebef; padding: 1px 4px; border-radius: 4px; }
kbd {
  display: inline-block; padding: 3px 6px; border-radius: 5px; background: #fff;
  border: 1px solid #c9c9d1; border-bottom-width: 2px; color: #1f2328;
}
termshow-player { margin: 14px 0 6px; }
.stills { display: flex; flex-direction: column; gap: 22px; margin-top: 18px; }
figure.still { margin: 0; padding: 14px; background: #fff; border: 1px solid #dcdce2;
  border-radius: 10px; width: fit-content; max-width: 100%; box-sizing: border-box; }
.pair { display: flex; flex-wrap: wrap; gap: 14px; }
.pair > div { max-width: 100%; }
.shot svg { display: block; max-width: 100%; height: auto; }
.tag { font-size: 12px; font-weight: 600; letter-spacing: .02em; margin: 0 0 6px;
  text-transform: uppercase; }
.tag.before { color: #8a6d1d; }
.tag.after { color: #1a7f37; }
.tag.terminal { color: #59636e; }
.tag.browser { color: #0b57d0; }
img.browser { display: block; max-width: 100%; height: auto; border: 1px solid #dcdce2;
  border-radius: 6px; }
figcaption { margin-top: 10px; max-width: 820px; }
figcaption .n { color: #59636e; font-variant-numeric: tabular-nums; margin-right: 6px; }
.missing { color: #8a6d1d; font-size: 13px; }
footer { max-width: 1240px; margin: 48px auto 32px; padding: 0 24px; color: #59636e;
  font-size: 12.5px; }
"""

#: The player draws a frame's text: this draws the PNGs on screen over it (the table
#: panel's table, which the recorder draws in half cells), as frame_svg does for stills
IMAGES_JS = """
document.querySelectorAll('script.gd-demo-images').forEach((script) => {
  const data = JSON.parse(script.textContent);
  const player = document.getElementById(data.player);
  const ns = 'http://www.w3.org/2000/svg';
  const make = (name, attrs) => {
    const el = document.createElementNS(ns, name);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    return el;
  };
  const screen = data.screen;
  const w = screen.font_size * 0.6, h = screen.font_size * screen.line_height;
  const box = (r) => ({x: r.col * w, y: r.row * h, width: r.width * w, height: r.height * h});
  let clips = 0;
  const tick = () => {
    const svg = player && player.querySelector('.gd-tp-svg svg');
    if (svg) {
      const time = player.currentTime;
      let at = null;
      for (const shot of data.track) if (shot.time <= time) at = shot;
      const items = at ? at.items : [];
      const key = JSON.stringify(items);
      const drawn = svg.querySelector('g.gd-demo-images');
      if (!drawn || drawn.dataset.key !== key) {
        if (drawn) drawn.remove();
        const group = make('g', {class: 'gd-demo-images',
                                 transform: `translate(${screen.padding},${screen.padding})`});
        group.dataset.key = key;
        for (const item of items) {
          const id = `gd-demo-player-clip-${++clips}`;
          const clip = make('clipPath', {id});
          for (const r of item.shown) clip.appendChild(make('rect', box(r)));
          const image = make('image', {...box(item.region), 'clip-path': `url(#${id})`,
            href: 'data:image/png;base64,' + data.images[item.image], preserveAspectRatio: 'none'});
          group.append(clip, image);
        }
        svg.appendChild(group);
      }
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
});
"""


def inline(text: str) -> str:
    """Plain text with `code` and **bold**, as HTML."""
    html = escape(text.strip())
    html = re.sub(r"`([^`]+)`", r"<code>\1</code>", html)
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html)


def _player_css() -> str:
    css = (PLAYER / "termshow.css").read_text()
    for name in ("JetBrainsMono-Regular.subset.woff2", "JetBrainsMono-Bold.subset.woff2"):
        data = base64.b64encode((PLAYER / name).read_bytes()).decode()
        css = css.replace(f"url({name})", f"url(data:font/woff2;base64,{data})")
    return css


def _json_script(data: Any) -> str:
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")


def _keys(keys: list[str] | None) -> str:
    return " ".join(f"<kbd>{escape(k)}</kbd>" for k in keys) + " " if keys else ""


def _took(step: dict[str, Any]) -> str:
    """How long a timed step took to show its rows, for its still's label."""
    took = step.get("took")
    if took is None:
        return ""
    return f" · rows in {took * 1000:,.0f} ms" if took < 1 else f" · rows in {took:,.1f} s"


def _shot(data: dict[str, Any], capture: dict[str, Any], step: dict[str, Any]) -> str:
    shot = capture["shots"][step["shot"]]
    images = [{**item, "src": capture["images"][item["image"]]} for item in shot.get("images", [])]
    window = tuple(shot["size"])
    svg = termshow.frame_svg(data, shot["frame"], step["highlights"], window, images, step["shown"])
    return f'<div class="shot">{svg}</div>'


def _image_track(scene_id: str, data: dict[str, Any], capture: dict[str, Any]) -> str:
    """The PNGs a scene's player shows over its frames (see IMAGES_JS), as of each shot."""
    if not capture.get("images"):
        return ""
    track = [{"time": shot["time"], "items": shot.get("images", [])} for shot in capture["shots"]]
    images = {
        "player": f"player-{scene_id}",
        "screen": data["screen"],
        "images": capture["images"],
        "track": track,
    }
    return f'<script type="application/json" class="gd-demo-images">{_json_script(images)}</script>'


def _browser(
    capture: dict[str, Any],
    step: dict[str, Any],
    body: str,
    before: tuple[dict, dict] | None = None,
    labels: tuple[str, str] = ("", ""),
) -> str:
    """A still's terminal (`body`) beside the HTML view's page, for a `browser` step; and
    beside the page before, too, if `before` (the "before" capture and its step) shot it."""
    browser = step.get("browser")
    if not browser:
        return body
    pages = _page(capture, browser, "browser", "Browser · the HTML view")
    if before is not None and before[1].get("browser"):
        then = _page(before[0], before[1]["browser"], "before", f"Browser · before · {labels[0]}")
        now = _page(capture, browser, "after", f"Browser · after · {labels[1]}")
        pages = f'<div class="pair">{then}{now}</div>'
    return f'<div class="pair"><div><p class="tag terminal">Terminal</p>{body}</div>{pages}</div>'


def _page(capture: dict[str, Any], browser: dict[str, Any], kind: str, label: str) -> str:
    """A capture's shot of the HTML view's page, with its tag (`label`, and what was done
    there first)."""
    did = browser.get("did") or ("a click" if browser.get("clicked") else "")
    clicked = f" · after {did}" if did else ""
    src = "data:image/png;base64," + capture["browsers"][browser["image"]]
    return (
        f'<div><p class="tag {kind}">{escape(label)}{escape(clicked)}</p>'
        f'<img class="browser" src="{src}" width="{browser["width"]}" '
        'alt="The HTML view\'s page"></div>'
    )


def scene_html(
    n: int,
    scene: dict[str, Any],
    after: tuple[dict, dict],
    before: tuple[dict, dict] | None,
    labels: tuple[str, str],
) -> str:
    data, capture = after
    cols = data["term"]["cols"]
    width = cols * termshow.FONT_SIZE * 0.6 + termshow.PADDING * 2 + 2
    parts = [
        f'<section id="{escape(scene["id"])}">',
        f"<h2>{n}. {inline(scene['title'])}</h2>",
    ]
    if scene.get("note"):
        parts.append(f'<p class="note">{inline(scene["note"])}</p>')
    parts.append(
        f'<termshow-player id="player-{escape(scene["id"])}" theme="dark" '
        f'style="max-width:{width:.0f}px">'
        f'<script type="application/json" class="gd-tp-manifest">{_json_script(data)}</script>'
        "</termshow-player>"
    )
    parts.append(_image_track(scene["id"], data, capture))
    if scene.get("compare") and before is None:
        parts.append(f'<p class="missing">No “before” capture from {escape(labels[0])}.</p>')
    parts.append('<div class="stills">')
    k = 0
    for i, step in enumerate(capture["steps"]):
        if not step["still"]:
            continue
        k += 1
        after_html = _shot(data, capture, step)
        was = None
        if before is not None and step.get("compare", True) and i < len(before[1]["steps"]):
            then = before[1]["steps"][i]
            was = (before[1], then)
            before_html = _shot(before[0], before[1], then)
            body = (
                '<div class="pair">'
                f'<div><p class="tag before">Before · {escape(labels[0])}{_took(then)}</p>'
                f"{before_html}</div>"
                f'<div><p class="tag after">After · {escape(labels[1])}{_took(step)}</p>'
                f"{after_html}</div>"
                "</div>"
            )
        elif step.get("took") is not None:
            body = f'<p class="tag after">{_took(step).removeprefix(" · ")}</p>{after_html}'
        else:
            body = after_html
        body = _browser(capture, step, body, was, labels)
        caption = (
            f'<span class="n">{n}.{k}</span>{_keys(step["keys"])}{inline(step["caption"] or "")}'
        )
        parts.append(
            f'<figure class="still" id="still-{escape(scene["id"])}-{k}">{body}'
            f"<figcaption>{caption}</figcaption></figure>"
        )
    parts.append("</div></section>")
    return "\n".join(parts)


def page_html(script: dict[str, Any], sections: list[str], meta: str) -> str:
    title = script.get("title", "Sweet demo")
    toc = "".join(
        f'<li><a href="#{escape(s["id"])}">{inline(s["title"])}</a></li>' for s in script["scenes"]
    )
    summary = f'<p class="summary">{inline(script["summary"])}</p>' if script.get("summary") else ""
    js = (PLAYER / "termshow.js").read_text().replace("</script", "<\\/script")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<style>{_player_css()}</style>
<style>{PAGE_CSS}</style>
</head>
<body>
<header>
<h1>{inline(title)}</h1>
<p class="meta">{meta}</p>
{summary}
<nav><ol>{toc}</ol></nav>
</header>
<main>
{"".join(sections)}
</main>
<footer>Recorded from the running viewer with <code>tools/demo</code>. Player: Termshow from
Great Docs (MIT). In a player, Space plays and pauses, and [ and ] step through the
chapters.</footer>
<script>{js}</script>
<script>{IMAGES_JS}</script>
</body>
</html>
"""
