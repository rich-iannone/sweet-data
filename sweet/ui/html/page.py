"""The HTML view's page: hand-written HTML, CSS, and a little JavaScript, with no build step.

The page is a frame for the parts the server sends (`parts.py`): the bar, the grid, the
steps, the rules, the table, and the plot. It opens a stream of server-sent events at
`/events`, puts each part it's sent in its place, and posts a click on a cell, a column, or
a sheet's tab to `/goto`. The server's Content-Security-Policy runs `/sweet.js` and nothing
else, so a script in a cell's value (or in a table) is only text.
"""

from __future__ import annotations

from html import escape

#: The page's styles: light, or dark where the browser asks for it. The table steps' table
#: keeps its own colors (it's the published table), on a card of its own.
CSS = """
:root {
  color-scheme: light dark;
  --bg: #ffffff; --fg: #1f2328; --muted: #656d76; --faint: #8c959f; --line: #d0d7de;
  --panel: #f6f8fa; --accent: #0969da; --accent-soft: #ddf4ff; --row: #f3f6fa;
  --select: rgba(9, 105, 218, .13); --chip: #eaeef2;
  --removed: #cf222e; --removed-bg: #ffebe9; --added: #116329; --added-bg: #dafbe1;
  --changed-bg: #fff8c5; --warn: #9a6700;
  --hl-yellow: #fff1a8; --hl-red: #ffd8d3; --hl-green: #cdf3d1; --hl-blue: #d4e6ff;
  --hl-magenta: #f5d3f1; --hl-cyan: #c9f0f0;
  --mono: "JetBrains Mono", "SF Mono", ui-monospace, Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0d1117; --fg: #e6edf3; --muted: #9198a1; --faint: #6e7681; --line: #30363d;
    --panel: #151b23; --accent: #4493f8; --accent-soft: #19304f; --row: #161c24;
    --select: rgba(68, 147, 248, .2); --chip: #262c36;
    --removed: #ff7b72; --removed-bg: #3c1618; --added: #56d364; --added-bg: #12301b;
    --changed-bg: #4a3b00; --warn: #d29922;
    --hl-yellow: #5c5000; --hl-red: #5c1a1a; --hl-green: #1a4d1a; --hl-blue: #1a2f5c;
    --hl-magenta: #4d1a4d; --hl-cyan: #0f4a4a;
  }
}
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--fg); }
body { font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
header {
  position: sticky; top: 0; z-index: 5; background: var(--panel);
  border-bottom: 1px solid var(--line); padding: 8px 16px;
}
.bar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 14px; }
.brand { font-weight: 700; letter-spacing: .01em; }
.sheets { display: flex; flex-wrap: wrap; gap: 4px; }
.sheets button {
  font: inherit; color: var(--fg); background: transparent; cursor: pointer;
  border: 1px solid var(--line); border-radius: 999px; padding: 1px 10px;
}
.sheets button:hover { border-color: var(--accent); }
.sheets button[aria-current] {
  background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600;
}
.where { color: var(--muted); font-variant-numeric: tabular-nums; }
.where b { color: var(--fg); font-weight: 600; }
.chip {
  display: inline-block; border-radius: 6px; padding: 1px 8px; font-size: 13px;
  background: var(--chip); color: var(--fg);
}
.chip.preview, .chip.applied { background: var(--changed-bg); }
.chip.history, .chip.lesson { background: var(--accent-soft); }
.said { flex-basis: 100%; }
.narration, .caption { margin: 6px 0 0; color: var(--fg); white-space: pre-line; }
.narration::before { content: "💬 "; }
.caption { color: var(--muted); }
#status { margin-left: auto; color: var(--muted); font-size: 13px; }
#status:empty { display: none; }
#status.closed, #status.error { color: var(--removed); }
#status button {
  font: inherit; margin-left: 6px; cursor: pointer; color: var(--accent);
  background: transparent; border: 1px solid var(--accent); border-radius: 6px;
}
.top { display: flex; align-items: center; gap: 12px; }
.top .bar { flex: 1; }
main {
  display: grid; grid-template-columns: minmax(0, 1fr) minmax(300px, 38%);
  gap: 16px; padding: 12px 16px 24px; align-items: start;
}
main.solo { grid-template-columns: minmax(0, 1fr); }
main.solo aside { display: none; }
@media (max-width: 900px) { main { grid-template-columns: minmax(0, 1fr); } }
aside { display: flex; flex-direction: column; gap: 16px; min-width: 0; }
aside > section:empty { display: none; }
.empty { color: var(--muted); padding: 32px 0; text-align: center; }
.problem { color: var(--removed); }
.hint { color: var(--muted); font-size: 13px; margin: 6px 0 0; }

/* The grid */
.scroll {
  overflow: auto; max-height: calc(100vh - 120px); border: 1px solid var(--line);
  border-radius: 8px; width: fit-content; max-width: 100%;
}
table.grid {
  border-collapse: separate; border-spacing: 0; font-size: 13px;
  font-variant-numeric: tabular-nums;
}
.grid th, .grid td {
  padding: 3px 10px; border-bottom: 1px solid var(--line); text-align: left;
  white-space: nowrap; max-width: 26em; overflow: hidden; text-overflow: ellipsis;
}
.grid th + th, .grid td + td { border-left: 1px solid var(--line); }
.grid thead th {
  position: sticky; top: 0; z-index: 2; background: var(--panel); vertical-align: bottom;
  cursor: pointer; font-weight: 400;
}
.grid .n {
  position: sticky; left: 0; z-index: 1; background: var(--panel); color: var(--faint);
  text-align: right; cursor: pointer; padding-left: 8px;
}
.grid thead .n { z-index: 3; cursor: default; }
.grid td { cursor: pointer; }
.grid .num { text-align: right; }
.h-name { font-weight: 600; }
.h-type { color: var(--muted); font-size: 12px; }
.h-spark { color: var(--accent); font: 12px/1.2 var(--mono); letter-spacing: -.5px; }
.sort { color: var(--accent); margin-left: 4px; }
.badge { color: var(--warn); font-weight: 600; }
th.cursor-col .h-name { color: var(--accent); }
th.cursor-col { box-shadow: inset 0 -2px var(--accent); }
:where(tr.cursor-row) td { background: var(--row); }
tr.onscreen .n { box-shadow: inset 3px 0 var(--accent); color: var(--muted); }
td.null { color: var(--faint); }
td.sel { background: var(--select); }
td.cursor {
  background: var(--accent-soft); outline: 2px solid var(--accent); outline-offset: -2px;
  font-weight: 600; scroll-margin: 72px 24px 8px 88px; /* (Clear of the header and gutter) */
}
/* (A highlight shows under the cursor and the selection: it's what an agent points at) */
td.hl-yellow { background: var(--hl-yellow); }
td.hl-red { background: var(--hl-red); }
td.hl-green { background: var(--hl-green); }
td.hl-blue { background: var(--hl-blue); }
td.hl-magenta { background: var(--hl-magenta); }
td.hl-cyan { background: var(--hl-cyan); }
tr.removed td:not(.n), td.removed { color: var(--removed); text-decoration: line-through; }
tr.removed td:not(.n) { background: var(--removed-bg); }
tr.added td:not(.n), td.added { color: var(--added); }
tr.added td:not(.n) { background: var(--added-bg); }
td.changed { background: var(--changed-bg); font-weight: 600; }
td.changed del { color: var(--removed); font-weight: 400; margin-right: 6px; }
td.changed ins { text-decoration: none; }
th.added .h-name { color: var(--added); text-decoration: underline; }
th.removed .h-name { color: var(--removed); text-decoration: line-through; }
.grid-note { color: var(--muted); font-size: 13px; margin: 6px 2px 0; }

/* The steps, the proposals, and the table */
.panel {
  border: 1px solid var(--line); border-radius: 8px; padding: 10px 14px 12px;
  background: var(--bg);
}
.panel h2 { font-size: 15px; margin: 0 0 6px; }
.panel h3 { font-size: 13px; margin: 12px 0 4px; color: var(--muted); font-weight: 600; }
.count { color: var(--muted); font-weight: 400; }
ol.steps { list-style: none; margin: 0; padding: 0; }
ol.steps li { padding: 2px 0; overflow-wrap: anywhere; }
.num { color: var(--muted); font-variant-numeric: tabular-nums; margin-right: 4px; }
.by { color: var(--muted); font-style: italic; margin-left: 6px; }
li.off .label { text-decoration: line-through; color: var(--muted); }
li.later { opacity: .5; }
.proposal { border-left: 3px solid var(--warn); padding: 4px 0 4px 10px; margin: 8px 0; }
.proposal.previewing { border-left-color: var(--accent); }
.proposal p { margin: 0; }
.effect { color: var(--fg); }
.summary { color: var(--muted); font-size: 13px; }
.proposal .scroll { margin-top: 6px; max-height: 220px; border-radius: 6px; }
.proposal table.grid { font-size: 12px; }
.proposal .grid td { cursor: default; }
ul.rules { list-style: none; margin: 4px 0 0; padding: 0; font-size: 13px; }
li.rule { overflow-wrap: anywhere; }
li.rule.bad { color: var(--removed); }
li.rule.warn { color: var(--warn); }
li.rule.good { color: var(--added); }
.gt-card {
  background: #fff; color: #333; border-radius: 6px; padding: 4px 8px; overflow: auto;
  border: 1px solid var(--line);
}
.plot-card {
  background: #fff; border-radius: 6px; padding: 4px; border: 1px solid var(--line);
}
.plot-card svg, .plot-card img { display: block; width: 100%; height: auto; }
pre.panel-text {
  margin: 4px 0 8px; font-size: 13px; white-space: pre-wrap; overflow-wrap: anywhere;
}
"""

#: The page's script: the stream of parts, and clicks that move the viewer's cursor
JS = """
'use strict';
(() => {
  const token = document.querySelector('meta[name="sweet-token"]').content;
  const status = document.getElementById('status');
  const main = document.querySelector('main');
  let source = null;
  let cursor = null;

  const say = (text, kind, button) => {
    status.className = kind || '';
    status.textContent = text;
    if (button) {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = button;
      b.addEventListener('click', connect);
      status.append(b);
    }
  };

  const apply = (update) => {
    for (const [name, html] of Object.entries(update.parts || {})) {
      const el = document.getElementById(name);
      if (!el) continue;
      // (A part comes whole: where its tables were scrolled to stays)
      const was = [...el.querySelectorAll('.scroll')].map((s) => [s.scrollLeft, s.scrollTop]);
      el.innerHTML = html;
      el.querySelectorAll('.scroll').forEach((s, i) => {
        if (was[i]) [s.scrollLeft, s.scrollTop] = was[i];
      });
    }
    if (update.title) document.title = update.title;
    const asides = ['steps', 'rules', 'table', 'plot', 'panel'].map((id) => document.getElementById(id));
    main.classList.toggle('solo', asides.every((el) => !el.innerHTML));
    const at = JSON.stringify(update.cursor || null);
    if (at !== cursor) {
      cursor = at;
      const cell = document.querySelector('#grid td.cursor');
      if (cell) cell.scrollIntoView({block: 'nearest', inline: 'nearest'});
    }
    document.documentElement.dataset.ready = '1';
  };

  function connect() {
    if (source) source.close();
    say('Connecting to the viewer…');
    source = new EventSource('/events?token=' + encodeURIComponent(token));
    source.addEventListener('update', (e) => {
      if (status.className !== 'error') say('');
      apply(JSON.parse(e.data));
    });
    source.addEventListener('moved', () => {
      source.close();
      say('This page stopped following: the viewer opened a newer one.', 'moved',
          'Follow here');
    });
    source.addEventListener('closed', () => {
      source.close();
      say('The viewer has closed.', 'closed');
    });
    source.onerror = () => {
      if (source.readyState === EventSource.CLOSED) {
        say("The viewer isn't answering: press B in it for a new page.", 'closed');
      } else {
        say('Reconnecting to the viewer…', 'waiting');
      }
    };
  }

  const go = (where) => {
    fetch('/goto', {
      method: 'POST',
      headers: {'Content-Type': 'application/json', 'X-Sweet-Token': token},
      body: JSON.stringify(where),
    }).then((response) => {
      if (!response.ok) response.text().then((text) => say(text, 'error'));
      else if (status.className === 'error') say('');
    }).catch(() => say("The viewer isn't answering.", 'error'));
  };

  document.addEventListener('click', (e) => {
    const tab = e.target.closest('#bar button[data-sheet]');
    if (tab) return go({sheet: tab.dataset.sheet});
    const cell = e.target.closest('#grid td, #grid th[data-name]');
    if (!cell) return;
    const table = cell.closest('table[data-sheet]');
    const row = cell.closest('tr[data-r]');
    const where = {sheet: table.dataset.sheet};
    if (cell.dataset.name !== undefined) where.column = cell.dataset.name;
    if (row) where.row = Number(row.dataset.r);
    go(where);
  });

  connect();
})();
"""


def page(token: str) -> str:
    """The page, with `token` for its requests to the server."""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="same-origin">
<meta name="sweet-token" content="{escape(token)}">
<link rel="icon" href="data:,">
<title>Sweet</title>
<style>{CSS}</style>
<script src="/sweet.js" defer></script>
</head>
<body>
<header><div class="top"><div id="bar" class="bar"><span class="brand">sweet</span></div>
<div id="status" role="status">Connecting to the viewer…</div></div></header>
<main class="solo">
<section id="grid"></section>
<aside><section id="steps"></section><section id="rules"></section><section id="table"></section>
<section id="plot"></section><section id="panel"></section></aside>
</main>
</body>
</html>
"""


def refused(message: str) -> str:
    """A page saying why a request was refused (a link without the viewer's token, say)."""
    return f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="referrer" content="same-origin"><title>Sweet</title>
<style>{CSS}</style></head>
<body><main class="solo"><p class="empty">{escape(message)}</p></main></body>
</html>
"""


def launcher(url: str) -> str:
    """A page that sends the browser on to `url`: the viewer opens this file, so the link's
    token isn't in the browser's command line, where other users can read it."""
    url = escape(url)
    return f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="referrer" content="same-origin">
<meta http-equiv="refresh" content="0;url={url}"><title>Sweet</title></head>
<body><p><a href="{url}">Open the HTML view</a></p></body>
</html>
"""
