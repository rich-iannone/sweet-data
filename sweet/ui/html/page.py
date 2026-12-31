"""The HTML view's page: hand-written HTML, CSS, and a little JavaScript, with no build step.

The page is a frame for the parts the server sends (`parts.py`): the bar, the grid, the
steps, the rules, the table, and the plot. It opens a stream of server-sent events at
`/events`, puts each part it's sent in its place, and posts a click on a cell, a column, or
a sheet's tab to `/goto` (a shift-click, or a drag across cells, selects them there). It
makes changes too, as the viewer would (`server.py` says how):

- A double-click on a cell edits it, in place (`/cell` says its value, and `/edit` sets it).
  While it's edited, the grid waits: a new one comes when it's done.
- Enter (or F2) edits the cell under the cursor, or sets the cells selected (`/cells`);
  Delete clears them; a paste (Ctrl+V, ⌘V) goes into them (`/paste`). A table (from a
  spreadsheet, say) asks first, as the viewer's paste does: into the cells, after the last
  row, or as a new sheet, and whether its first row is column names.
- Copy (Ctrl+C, ⌘C) copies the cells selected, as y does (`/copy`): as tab-separated text,
  and as an HTML table, which spreadsheets paste as cells. (The browser copies only what the
  page has when it's asked, so the page has a copy ready a moment after the cells are
  chosen; a big one comes to the clipboard when it's made.)
- Undo and Redo (Ctrl+Z and Ctrl+Y, ⌘Z and ⇧⌘Z) undo the last change, as u and U do
  (`/undo`).
- The line under the bar runs steps, as the viewer's command line (:) does (`/step`).
- A proposal's buttons accept it or reject it (`/decide`), asking first if it breaks error
  rules.

When the page can't change anything (another viewer has control, say), the server says why
(`locked`), and the line says it. The server's Content-Security-Policy runs `/sweet.js` and
nothing else, so a script in a cell's value (or in a table) is only text.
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
#status { margin-left: auto; color: var(--muted); font-size: 13px; white-space: pre-line; }
#status:empty { display: none; }
#status.closed, #status.error { color: var(--removed); }
#status.note { color: var(--fg); }
#status button {
  font: inherit; margin-left: 6px; cursor: pointer; color: var(--accent);
  background: transparent; border: 1px solid var(--accent); border-radius: 6px;
}
.top { display: flex; align-items: center; gap: 12px; }
.top .bar { flex: 1; }
.line { display: flex; align-items: center; gap: 6px; margin-top: 6px; }
.line label { color: var(--muted); font: 600 13px var(--mono); }
.line input {
  flex: 1; min-width: 0; font: 13px var(--mono); color: var(--fg); background: var(--bg);
  border: 1px solid var(--line); border-radius: 6px; padding: 3px 8px;
}
.line input:focus { outline: 2px solid var(--accent); outline-offset: -1px; }
.line.locked input { background: var(--panel); color: var(--muted); }
.line button, .decide button {
  font: inherit; font-size: 13px; cursor: pointer; color: var(--fg); background: var(--bg);
  border: 1px solid var(--line); border-radius: 6px; padding: 1px 10px;
}
.line button:disabled, .decide button:disabled { cursor: default; opacity: .5; }
body.selecting { user-select: none; cursor: cell; }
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
  overflow: auto; max-height: calc(100vh - 152px); border: 1px solid var(--line);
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
table.grid.editable tbody td:not(.n) { cursor: cell; }
td.editing { padding: 0; outline: 2px solid var(--accent); outline-offset: -2px; }
.cell-input {
  font: inherit; width: 100%; min-width: 8em; border: 0; padding: 3px 10px; outline: none;
  color: var(--fg); background: var(--bg);
}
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
.proposal p.decide { display: flex; gap: 6px; margin-top: 6px; }
.decide button[data-decide="accept"]:enabled { border-color: var(--added); color: var(--added); }
.decide button[data-decide="reject"] { border-color: var(--removed); color: var(--removed); }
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

/* Copying (what's selected for the browser to copy, out of sight) and pasting a table */
#copy-target {
  position: fixed; top: 0; left: 0; width: 1px; height: 1px; overflow: hidden; opacity: 0;
  pointer-events: none; white-space: pre;
}
dialog#paste {
  width: min(720px, 94vw); border: 1px solid var(--line); border-radius: 10px;
  padding: 14px 18px 16px; color: var(--fg); background: var(--bg);
  box-shadow: 0 10px 30px rgba(0, 0, 0, .25);
}
dialog#paste::backdrop { background: rgba(0, 0, 0, .3); }
#paste h2 { font-size: 16px; margin: 0; }
#paste .scroll { margin-top: 10px; max-height: 230px; }
#paste .grid th, #paste .grid td { cursor: default; max-width: 14em; }
#paste .grid thead th { font-weight: 600; }
#paste-more:empty, #paste-error:empty { display: none; }
.check { display: flex; align-items: center; gap: 6px; margin-top: 10px; }
#paste fieldset { border: 0; margin: 10px 0 0; padding: 0; }
#paste legend { font-weight: 600; padding: 0; margin-bottom: 4px; }
.place {
  display: grid; grid-template-columns: auto 10em 1fr; gap: 8px; align-items: baseline;
  padding: 3px 6px; border-radius: 6px; cursor: pointer;
}
.place:hover { background: var(--row); }
.place .note { color: var(--muted); font-size: 13px; overflow-wrap: anywhere; }
.place.off { cursor: default; }
.place.off b { color: var(--faint); font-weight: 600; }
.place.off .note { font-style: italic; }
.place.off:hover { background: transparent; }
#paste-error { margin: 8px 0 0; }
.buttons { display: flex; justify-content: flex-end; gap: 8px; margin: 14px 0 0; }
.buttons button {
  font: inherit; cursor: pointer; color: var(--fg); background: var(--bg);
  border: 1px solid var(--line); border-radius: 6px; padding: 3px 14px;
}
.buttons button[type="submit"] {
  color: #fff; background: var(--accent); border-color: var(--accent); font-weight: 600;
}
.buttons button:disabled { cursor: default; opacity: .5; }
"""

#: The page's script: the stream of parts, clicks that move the viewer's cursor, and changes
JS = """
'use strict';
(() => {
  const token = document.querySelector('meta[name="sweet-token"]').content;
  const status = document.getElementById('status');
  const main = document.querySelector('main');
  const line = document.getElementById('line');
  const lineText = line.querySelector('input');
  const lineRun = line.querySelector('button[type="submit"]');
  const undoButton = document.getElementById('undo');
  const redoButton = document.getElementById('redo');
  const mac = /Mac|iPhone|iPad/.test(navigator.platform);
  const keys = mac ? {undo: '⌘Z', redo: '⇧⌘Z', copy: '⌘C'}
    : {undo: 'Ctrl+Z', redo: 'Ctrl+Y', copy: 'Ctrl+C'};
  const pasteDialog = document.getElementById('paste');
  let source = null;
  let cursor = null;
  let sheet = null;  // The sheet the page shows
  let locked = 'Connecting to the viewer…';  // Why the page can't change it ('' if it can)
  let selection = null;  // The cells selected, as the viewer says (sent back with a change)
  let history = {undo: '', redo: ''};  // What undo (redo) would undo ('' for nothing)
  let version = null;  // The data's version, as the viewer says (a copy's stale once it changes)
  let editing = null;  // The cell being edited: {td, html, input, send, done, saving}
  let held = null;  // A grid that came while it was
  let noted = 0;

  const say = (text, kind, button) => {
    noted += 1;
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

  // Say something for a while (a change made, or why not)
  const note = (text, kind) => {
    say(text, kind || 'note');
    const at = noted;
    setTimeout(() => { if (noted === at) say(''); }, kind === 'error' ? 12000 : 6000);
  };

  const put = (name, html) => {
    const el = document.getElementById(name);
    if (!el) return;
    // (A part comes whole: where its tables were scrolled to stays)
    const was = [...el.querySelectorAll('.scroll')].map((s) => [s.scrollLeft, s.scrollTop]);
    el.innerHTML = html;
    el.querySelectorAll('.scroll').forEach((s, i) => {
      if (was[i]) [s.scrollLeft, s.scrollTop] = was[i];
    });
  };

  // The undo and redo buttons: what they'd do (or why they can't)
  const buttons = () => {
    for (const [button, what, key] of [[undoButton, history.undo, keys.undo],
                                       [redoButton, history.redo, keys.redo]]) {
      const verb = button.textContent;
      button.disabled = Boolean(locked) || !what;
      const nothing = `Nothing to ${verb.toLowerCase()}`;
      button.title = locked || (what ? `${verb}: ${what} (${key})` : nothing);
    }
  };

  const lock = (why) => {
    locked = why || '';
    lineText.disabled = lineRun.disabled = Boolean(locked);
    lineText.placeholder = locked || lineText.dataset.placeholder;
    line.classList.toggle('locked', Boolean(locked));
    line.title = locked;
    buttons();
  };

  // Mark where the cursor is in the grid there is (one that waits while a cell's edited)
  const mark = (at) => {
    const table = document.querySelector('#grid table[data-sheet]');
    if (!table || !at || at[0] !== table.dataset.sheet) return;
    for (const name of ['cursor', 'cursor-row', 'cursor-col']) {
      table.querySelectorAll('.' + name).forEach((el) => el.classList.remove(name));
    }
    const [, row, column] = at;
    const tr = table.querySelector(`tbody tr[data-r="${row}"]`);
    if (tr) tr.classList.add('cursor-row');
    if (column == null) return;
    const named = `[data-name="${CSS.escape(column)}"]`;
    table.querySelector('thead th' + named)?.classList.add('cursor-col');
    tr?.querySelector('td' + named)?.classList.add('cursor');
  };

  const apply = (update) => {
    for (const [name, html] of Object.entries(update.parts || {})) {
      if (name === 'grid' && editing) {  // (Till the edit's done: the cursor moves in it now)
        held = html;
        mark(update.cursor);
      } else put(name, html);
    }
    if (update.title) document.title = update.title;
    sheet = update.cursor ? update.cursor[0] : null;
    if ('selection' in update) selection = update.selection;
    if ('version' in update) version = update.version;
    if ('undo' in update) history = {undo: update.undo || '', redo: update.redo || ''};
    if ('locked' in update) lock(update.locked);
    const asides = ['steps', 'rules', 'table', 'plot', 'panel'].map((id) => document.getElementById(id));
    main.classList.toggle('solo', asides.every((el) => !el.innerHTML));
    const at = JSON.stringify(update.cursor || null);
    if (at !== cursor && !editing) {
      cursor = at;
      const cell = document.querySelector('#grid td.cursor');
      const chosen = document.querySelectorAll('#grid td.sel');  // (Its far corner first:
      const near = {block: 'nearest', inline: 'nearest'};        // a selection that fits shows whole)
      if (cell && chosen.length) chosen[chosen.length - 1].scrollIntoView(near);
      if (cell) cell.scrollIntoView(near);
    }
    copyAhead();
    document.documentElement.dataset.ready = '1';
  };

  function connect() {
    if (source) source.close();
    say('Connecting to the viewer…');
    source = new EventSource('/events?token=' + encodeURIComponent(token));
    source.addEventListener('update', (e) => {
      if (status.className === '' || status.className === 'waiting') say('');
      apply(JSON.parse(e.data));
    });
    source.addEventListener('moved', () => {
      source.close();
      lock('This page stopped following the viewer');
      say('This page stopped following: the viewer opened a newer one.', 'moved',
          'Follow here');
    });
    source.addEventListener('closed', () => {
      source.close();
      lock('The viewer has closed');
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

  const post = (path, body) => fetch(path, {
    method: 'POST',
    headers: {'Content-Type': 'application/json', 'X-Sweet-Token': token},
    body: JSON.stringify(body),
  });

  // A change's answer: what's said of it, or an error saying why not (and its status, and,
  // for a change to confirm, the question)
  const change = async (path, body) => {
    const response = await post(path, body);
    if (response.ok) return response.json();
    const error = new Error();
    error.status = response.status;
    if ((response.headers.get('Content-Type') || '').startsWith('application/json')) {
      error.confirm = (await response.json()).confirm;
    } else {
      error.message = await response.text();
    }
    throw error;
  };

  const failed = (e) => note(e.status ? e.message : "The viewer isn't answering.", 'error');

  // (A click that moves the cursor clears only its own error: a double-click's clicks
  // answer after it, and would clear why the cell can't be edited)
  let wentWrong = -1;  // The note saying why a click didn't move the cursor (its number)
  const go = (where) => {
    const wrong = (text) => {
      say(text, 'error');
      wentWrong = noted;
    };
    return post('/goto', where).then(async (response) => {
      if (!response.ok) return wrong(await response.text());
      const moved = await response.json();
      if ('selection' in moved) selection = moved.selection;
      copyAhead();
      if (wentWrong === noted) say('');
    }).catch(() => wrong("The viewer isn't answering."));
  };

  // The grid, if the page may change its cells (else say why not)
  const editable = () => {
    const table = document.querySelector('#grid table[data-basis]');
    if (!table && locked) note(locked, 'error');
    return table;
  };

  // -- editing a cell, or the cells selected --

  const finish = () => {
    const was = editing;
    editing = null;
    if (was && was.input && was.td.isConnected) {
      was.td.classList.remove('editing');
      was.td.innerHTML = was.html;
    }
    if (held !== null) {
      const grid = held;
      held = null;
      put('grid', grid);
    }
  };

  // An input in `td`, for what `now` sets (`now.send(text)` sends it)
  const open = (now, text, label, hint) => {
    const {td} = now;
    const input = document.createElement('input');
    input.className = 'cell-input';
    input.value = text;
    input.placeholder = 'blank for null';
    input.setAttribute('aria-label', label);
    Object.assign(now, {html: td.innerHTML, input});
    td.classList.add('editing');
    td.replaceChildren(input);
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        save(now);
      } else if (e.key === 'Escape') {
        e.preventDefault();
        finish();
        say('');
      }
    });
    input.addEventListener('blur', () => {
      if (editing === now && !now.saving) finish();
    });
    input.focus();
    input.select();
    note(hint);
  };

  const edit = (td) => {
    const row = td.closest('tr[data-id]');
    const table = td.closest('table[data-basis]');
    if (!row || !table) {
      if (locked) note(locked, 'error');
      return;
    }
    if (editing) finish();
    const where = {
      sheet: table.dataset.sheet, row: Number(row.dataset.r), id: Number(row.dataset.id),
      column: td.dataset.name, basis: table.dataset.basis,
    };
    const now = {td};
    editing = now;
    change('/cell', where).then((cell) => {
      if (editing !== now) return;
      now.send = (text) => change('/edit', {sheet: where.sheet, id: cell.id, column: cell.column,
                                            basis: cell.basis, text});
      now.done = `Set ${cell.column}: ${keys.undo} undoes it`;
      open(now, cell.text, `${cell.column} (${cell.type})`,
           `${cell.column} (${cell.type}): Enter sets it, Esc leaves it`);
    }).catch((e) => {
      if (editing === now) finish();
      failed(e);
    });
  };

  const size = (chosen) => {
    const rows = chosen.rows[1] - chosen.rows[0];
    const columns = chosen.columns.length;
    return {rows, columns, one: rows === 1 && columns === 1};
  };

  // Enter: edit the cell under the cursor, or set the cells selected (to one value)
  const editSelection = () => {
    const table = editable();
    if (!table || !selection) return;
    const cell = table.querySelector('tbody td.cursor');
    const chosen = selection;
    const {rows, columns, one} = size(chosen);
    if (one) {
      if (cell) edit(cell);
      return;
    }
    const td = cell || table.querySelector('tbody td.sel');
    if (!td) {
      return note("The cells selected aren't on the page: scroll the viewer to them", 'error');
    }
    if (editing) finish();
    const count = `${(rows * columns).toLocaleString()} cells`;
    const now = {td, done: `Set ${count}: ${keys.undo} undoes it`};
    now.send = (text) => change('/cells', {sheet: table.dataset.sheet, basis: table.dataset.basis,
                                           selection: chosen, text});
    editing = now;
    open(now, '', `The ${count} selected`,
         `Set ${count} (${rows} × ${columns}): Enter sets them, Esc leaves them`);
  };

  // Delete: clear the cells selected (or the cursor's)
  const clearSelection = () => {
    const table = editable();
    if (!table || !selection) return;
    const one = size(selection).one && selection.columns[0];
    const body = {sheet: table.dataset.sheet, basis: table.dataset.basis, selection, text: ''};
    change('/cells', body).then((done) => {
      note(`${done.said || `Cleared ${one}`}: ${keys.undo} undoes it`);
    }).catch(failed);
  };

  const save = (now) => {
    const {input} = now;
    now.saving = true;
    now.send(input.value).then((done) => {
      if (editing === now) finish();
      note(done.said ? `${done.said}: ${keys.undo} undoes it` : now.done);
    }).catch((e) => {
      now.saving = false;
      if (e.status === 400 && editing === now) {  // (The value doesn't fit: try another)
        note(e.message, 'error');
        input.focus();
        return;
      }
      if (editing === now) finish();
      failed(e);
    });
  };

  // -- undo, and pasting --

  const undo = (redo) => {
    const table = editable();
    if (!table || !(redo ? history.redo : history.undo)) return;
    const body = {sheet: table.dataset.sheet, basis: table.dataset.basis, redo};
    change('/undo', body).then((done) => note(done.said)).catch(failed);
  };
  undoButton.addEventListener('click', () => undo(false));
  redoButton.addEventListener('click', () => undo(true));

  // (Keys and pastes in an input are its own)
  const typing = (target) => target.closest && target.closest('input, textarea, select');

  // What's said of a paste (a new sheet's isn't undone: it's closed)
  const pasted = (done) => note(done.made ? done.said : `${done.said}: ${keys.undo} undoes it`);

  document.addEventListener('paste', (e) => {
    if (typing(e.target) || editing || pasteDialog.open) return;
    if (!document.querySelector('#grid table[data-sheet]')) return;
    e.preventDefault();
    const table = editable();
    if (!table || !selection) return;
    const text = e.clipboardData ? e.clipboardData.getData('text/plain') : '';
    if (!text.trim()) return note("There's nothing to paste", 'error');
    const body = {sheet: table.dataset.sheet, basis: table.dataset.basis, selection, text};
    change('/paste', body).then((done) => (done.ask ? ask(body, done.ask) : pasted(done)))
      .catch(failed);
  });

  // -- pasting a table: where it goes, asked first (as the viewer's paste asks) --

  const pasteForm = document.getElementById('paste-form');
  const pasteHeader = document.getElementById('paste-header');
  const pasteError = document.getElementById('paste-error');
  const pasteButton = pasteForm.querySelector('button[type="submit"]');
  let pasting = null;  // The table asked about: {body (its paste), ask (what to show), busy}

  const tableRow = (texts, tag) => {
    const tr = document.createElement('tr');
    for (const text of texts) {
      const cell = document.createElement(tag);
      cell.textContent = text;
      tr.append(cell);
    }
    return tr;
  };

  // Show the table, and where each place puts it, as the header choice reads it
  const describe = () => {
    const {ask: asked} = pasting;
    const choice = asked.choices[pasteHeader.checked ? 1 : 0];
    const wide = asked.wide ? ['…'] : [];
    document.getElementById('paste-about').textContent = `${choice.size}, from ${asked.from}`;
    const head = document.createElement('thead');
    if (choice.names) head.append(tableRow([...choice.names, ...wide], 'th'));
    const body = document.createElement('tbody');
    for (const row of choice.rows) body.append(tableRow([...row, ...wide], 'td'));
    document.getElementById('paste-table').replaceChildren(head, body);
    const more = choice.more;
    document.getElementById('paste-more').textContent = more
      ? `and ${more.toLocaleString()} more row${more === 1 ? '' : 's'}` : '';
    const was = pasteForm.querySelector('input[name="place"]:checked');
    const open = (place) => choice.places.some((p) => p.place === place && !p.problem);
    const chosen = was && open(was.value) ? was.value : choice.default;
    const places = document.getElementById('paste-places');
    const options = choice.places.map((p) => {
      const label = document.createElement('label');
      label.className = p.problem ? 'place off' : 'place';
      const input = document.createElement('input');
      Object.assign(input, {type: 'radio', name: 'place', value: p.place,
                            disabled: p.problem, checked: p.place === chosen});
      const title = document.createElement('b');
      title.textContent = p.title;
      const why = document.createElement('span');
      why.className = 'note';
      why.textContent = p.note;
      label.append(input, title, why);
      return label;
    });
    places.replaceChildren(places.querySelector('legend'), ...options);
  };

  const ask = (body, asked) => {
    pasting = {body, ask: asked, busy: false};
    pasteHeader.checked = asked.header;
    pasteHeader.disabled = !asked.names;
    pasteError.textContent = '';
    pasteButton.disabled = false;
    describe();
    say('');
    pasteDialog.showModal();
    pasteForm.querySelector('input[name="place"]:checked')?.focus();
  };

  const paste = () => {
    const now = pasting;
    if (!now || now.busy) return;
    const place = pasteForm.querySelector('input[name="place"]:checked');
    if (!place) {
      pasteError.textContent = 'Pick where to paste the table';
      return;
    }
    now.busy = pasteButton.disabled = true;
    change('/paste', {...now.body, place: place.value, header: pasteHeader.checked})
      .then((done) => {
        if (pasting === now) pasteDialog.close();
        pasted(done);
      }).catch((e) => {
        now.busy = pasteButton.disabled = false;
        if (pasting === now && e.status === 400) {  // (It doesn't fit: the dialog says why)
          pasteError.textContent = e.message;
          return;
        }
        if (pasting === now) pasteDialog.close();
        failed(e);
      });
  };

  pasteHeader.addEventListener('change', () => {
    if (!pasting) return;
    pasteError.textContent = '';
    describe();
  });
  pasteForm.addEventListener('submit', (e) => {
    e.preventDefault();
    paste();
  });
  pasteForm.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.target.closest('button')) {
      e.preventDefault();
      paste();
    }
  });
  document.getElementById('paste-cancel').addEventListener('click', () => pasteDialog.close());
  pasteDialog.addEventListener('close', () => { pasting = null; });

  // -- copying the cells selected, as the viewer's y does --

  // (The browser's copy takes only what the page has then: so a copy of the cells is made a
  // moment after they're chosen, if there aren't more than this many)
  const AHEAD = 10000;
  const copyTarget = document.getElementById('copy-target');
  let copied = null;  // A copy of the cells selected: {key, done (its promise), copy, error}
  let ahead = 0;

  const copyKey = () => JSON.stringify([sheet, selection, version]);
  const current = () => (copied && copied.key === copyKey() ? copied : null);

  // A copy of the cells selected (the one made, if it's of them)
  const copy = () => {
    if (current()) return copied.done;
    const now = {key: copyKey()};
    now.done = change('/copy', {sheet, selection}).then((made) => {
      now.copy = made;
      return made;
    }, (e) => {
      if (e.status === 400) now.error = e;  // (Why they can't be: said when they're copied)
      else if (copied === now) copied = null;  // (Out of step, say: made again when asked)
      throw e;
    });
    now.done.catch(() => {});
    copied = now;
    return now.done;
  };

  const copyAhead = () => {
    clearTimeout(ahead);
    if (!sheet || !selection || current()) return;
    const {rows, columns} = size(selection);
    if (rows * columns <= AHEAD) ahead = setTimeout(copy, 200);
  };

  // Whether a copy is the cells' (not text selected on the page, or in an input)
  const ours = (target) => {
    if (typing(target) || editing || pasteDialog.open || !sheet || !selection) return false;
    if (!document.querySelector('#grid table[data-sheet]')) return false;
    const chosen = window.getSelection();
    return !chosen || chosen.isCollapsed || copyTarget.contains(chosen.anchorNode);
  };

  const again = () => note(`Copied: press ${keys.copy} again for the clipboard`);

  // ⌘C (Ctrl+C) with the copy made: the browser copies (the copy target, selected for it, as
  // Safari copies only what's selected), and the copy event puts the cells in. Else the
  // clipboard's given them as they come (or, in a browser that can't, ⌘C again has them).
  const copyKeyed = (e) => {
    const now = current();
    if (now && (now.copy || now.error)) {
      const range = document.createRange();
      range.selectNodeContents(copyTarget);
      window.getSelection().removeAllRanges();
      window.getSelection().addRange(range);
      return;
    }
    e.preventDefault();
    const done = copy();
    if (window.ClipboardItem && navigator.clipboard && navigator.clipboard.write) {
      const blob = (kind, part) => done.then((made) => new Blob([made[part]], {type: kind}));
      const item = {'text/plain': blob('text/plain', 'text')};
      if (!size(selection).one) item['text/html'] = blob('text/html', 'html');
      navigator.clipboard.write([new ClipboardItem(item)])
        .then(() => done.then((made) => note(made.said)))
        .catch(() => done.then(again, failed));
      return;
    }
    note('Copying the cells…');
    done.then(again, failed);
  };

  document.addEventListener('copy', (e) => {
    if (!ours(e.target)) return;
    const chosen = window.getSelection();
    if (chosen && copyTarget.contains(chosen.anchorNode)) chosen.removeAllRanges();
    e.preventDefault();  // (Not the copy target's text)
    const now = current();
    if (now && now.copy && e.clipboardData) {
      e.clipboardData.setData('text/plain', now.copy.text);
      if (now.copy.html) e.clipboardData.setData('text/html', now.copy.html);
      return note(now.copy.said);
    }
    if (now && now.error) return failed(now.error);
    note('Copying the cells…');
    copy().then(again, failed);
  });

  document.addEventListener('keydown', (e) => {
    if (e.isComposing || typing(e.target) || editing || pasteDialog.open) return;
    const key = e.key.toLowerCase();
    if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && key === 'c') {
      if (ours(e.target)) copyKeyed(e);
      return;
    }
    if ((e.ctrlKey || e.metaKey) && !e.altKey && (key === 'z' || key === 'y')) {
      e.preventDefault();
      undo(key === 'y' || e.shiftKey);
      return;
    }
    if (e.ctrlKey || e.metaKey || e.altKey || e.target.closest('button')) return;
    if (e.key === 'Enter' || e.key === 'F2') {
      e.preventDefault();
      editSelection();
    } else if (e.key === 'Delete' || e.key === 'Backspace') {
      e.preventDefault();
      clearSelection();
    }
  });

  // -- selecting: a shift-click, or a drag across the cells --

  let drag = null;  // A drag: {sheet, anchor, last, to, busy, moved} (rows and columns)
  let dragged = false;  // (A drag's click, when it ends, isn't one)
  const cellAt = (target) => {
    const td = target.closest && target.closest('#grid tbody td[data-name]');
    const row = td && td.closest('tr[data-r]');
    return row ? [Number(row.dataset.r), td.dataset.name] : null;
  };
  // (One move at a time, to the latest cell: the viewer keeps up)
  const dragOn = (d) => {
    if (d.busy || !d.to) return;
    const [row, column] = d.to;
    d.to = null;
    d.busy = true;
    go({sheet: d.sheet, row, column, anchor: d.anchor}).finally(() => {
      d.busy = false;
      dragOn(d);
    });
  };
  document.addEventListener('mousedown', (e) => {
    dragged = false;
    const at = e.button === 0 && !e.target.closest('.cell-input') && cellAt(e.target);
    if (!at) return;
    if (e.shiftKey) {
      e.preventDefault();  // (Not the browser's selection of the text)
      return;
    }
    const table = e.target.closest('table[data-sheet]');
    drag = {sheet: table.dataset.sheet, anchor: at, last: at, to: null, busy: false,
            moved: false};
  });
  document.addEventListener('mouseover', (e) => {
    if (!drag || !(e.buttons & 1)) return;
    const at = cellAt(e.target);
    if (!at || (at[0] === drag.last[0] && at[1] === drag.last[1])) return;
    drag.last = drag.to = at;
    if (!drag.moved) {
      drag.moved = true;
      document.body.classList.add('selecting');
      window.getSelection().removeAllRanges();
    }
    dragOn(drag);
  });
  document.addEventListener('mouseup', () => {
    if (!drag) return;
    dragged = drag.moved;
    drag = null;
    document.body.classList.remove('selecting');
  });

  // -- steps and proposals --

  line.addEventListener('submit', (e) => {
    e.preventDefault();
    const text = lineText.value.trim();
    if (!text || !sheet || locked) return;
    change('/step', {sheet, text}).then((done) => {
      lineText.value = '';
      if (done.said) note(done.said);
    }).catch(failed);
  });

  const decide = (ask) => {
    change('/decide', ask).then((done) => note(done.said)).catch((e) => {
      if (e.confirm) {
        if (window.confirm(e.confirm)) decide({...ask, confirmed: true});
        return;
      }
      failed(e);
    });
  };

  document.addEventListener('click', (e) => {
    if (dragged) {
      dragged = false;
      return;
    }
    if (e.target.closest('.cell-input')) return;
    const button = e.target.closest('#steps button[data-decide]');
    if (button) {
      const proposal = button.closest('[data-proposal]').dataset.proposal;
      return decide({sheet, proposal, accept: button.dataset.decide === 'accept'});
    }
    const tab = e.target.closest('#bar button[data-sheet]');
    if (tab) return go({sheet: tab.dataset.sheet});
    const cell = e.target.closest('#grid td, #grid th[data-name]');
    if (!cell) return;
    const table = cell.closest('table[data-sheet]');
    const row = cell.closest('tr[data-r]');
    const where = {sheet: table.dataset.sheet};
    if (cell.dataset.name !== undefined) where.column = cell.dataset.name;
    if (row) where.row = Number(row.dataset.r);
    if (e.shiftKey) where.extend = true;
    go(where);
  });

  document.addEventListener('dblclick', (e) => {
    const td = e.target.closest('#grid tbody td[data-name]');
    if (td && !e.target.closest('.cell-input')) edit(td);
  });

  lock(locked);
  connect();
})();
"""

#: What the line under the bar says it's for
LINE = (
    "Steps, as : in the viewer writes them: filter revenue > 0, sort -revenue, "
    "mutate tax = revenue * 0.2, … (| between them)"
)


def page(token: str) -> str:
    """The page, with `token` for its requests to the server."""
    line = escape(LINE)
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
<div id="status" role="status">Connecting to the viewer…</div></div>
<form id="line" class="line" autocomplete="off"><label for="line-text">:</label>
<input id="line-text" name="line" spellcheck="false" aria-label="Steps" data-placeholder="{line}">
<button type="submit">Run</button>
<button type="button" id="undo" disabled>Undo</button>
<button type="button" id="redo" disabled>Redo</button></form></header>
<main class="solo">
<section id="grid"></section>
<aside><section id="steps"></section><section id="rules"></section><section id="table"></section>
<section id="plot"></section><section id="panel"></section></aside>
</main>
<span id="copy-target" aria-hidden="true">cells</span>
<dialog id="paste" aria-labelledby="paste-title"><form id="paste-form" autocomplete="off">
<h2 id="paste-title">Paste a table</h2>
<p id="paste-about" class="hint"></p>
<div class="scroll"><table id="paste-table" class="grid"></table></div>
<p id="paste-more" class="hint"></p>
<label class="check"><input type="checkbox" id="paste-header"> First row is column names</label>
<fieldset id="paste-places"><legend>Paste it</legend></fieldset>
<p id="paste-error" class="problem" role="alert"></p>
<p class="buttons"><button type="button" id="paste-cancel">Cancel</button>
<button type="submit">Paste</button></p>
</form></dialog>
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
