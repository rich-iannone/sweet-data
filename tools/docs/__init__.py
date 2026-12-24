"""What the docs site shows that a build can't make: its terminal recordings, their stills, and
its logo.

The site (`docs/`: `great-docs.yml`, `index.qmd`, and `user_guide/`) is built by Great Docs,
with Quarto 2 (`q2`) rendering it. The build plays terminal recordings with Termshow, and
doesn't run Sweet, so they're made here and committed, as Termshow bundles and SVGs:

    uv run python -m tools.docs logo              # docs/assets/hero.{light,dark}.svg
    uv run python -m tools.docs record [NAME...]  # docs/assets/termshow/NAME.termshow.json,
                                                  # and docs/assets/stills/NAME-*.svg
    uv run python -m tools.docs export [NAME...]  # the same, from the kept recordings
    uv run python -m tools.docs agents            # docs/assets/termshow/agent-*.termshow.json

`record` runs each script in `recordings/` (a Termshow script, `NAME.termshow.yml`) in a new
shell in a real terminal, with this checkout's `sweet` first on the PATH, in a fresh folder.
Besides Termshow's own keys, a script can have:

    files:      the sample tables it needs (from `demos/docs_data.py`), and files from the
                repository by their paths (like `examples/sensor_feed.py`)
    write:      more files for the folder, by name, with their text
    clipboard:  what the clipboard has in it to paste
    title:      the player's label for the bundle
    stills:     pictures of it for the pages, each with a `name:` and an `at:` (a marker's
                label as text, for the last screen of its chapter, "label + seconds", or a
                time), written as docs/assets/stills/NAME-name.svg; `keycast: false` leaves
                out the keycast's strip, for a still with no keys to show
    player:     false for a recording made only for its stills, which writes no bundle

The shell, its environment, the terminal's colors (Sweet's own background), and its window are
filled in here, so a script only has its `steps:` and what's shown over them. Each `marker:`
step is a chapter, whose label the player shows in its title bar (and a still, in its own);
a label writes its key as `` `t`{.key} · the steps ``, drawn as a key cap, and an `at:` names
it as its text (`t · the steps`). The keycast is on: the keys the steps press, and a `type:`
of one character, show below the screen, named as the guide names them (`tools/keys.py`).
Stand-ins for `pbcopy` and `pbpaste` come first on the PATH, so a recording that copies or
pastes uses a file in its home folder, not the system clipboard. With `--snap`, a PNG of each
chapter's last screen is written beside the recording, to check by eye.

A still is an SVG with the player's font in it, so it looks like the player wherever it's
shown. A page shows it as `![What's on screen](../assets/stills/NAME-name.svg){.lightbox}`,
with a `caption=` saying what to notice, and markers over it with `annotations=` (Great Docs'
lightbox).

Recordings, their scripts as run, and snaps are kept in `.docs-work/` (gitignored). `export`
makes the bundles and stills again from them, for a change to what's shown that needs no new
recording.

`agents` records the agent scenes in `demos/docs-agents.yml` with `tools.demo` (an agent
beside the viewer, in a scratch Rex session) and copies their bundles here; with `--snap`,
`tools.demo` writes its stills too.

These need Great Docs (`great-docs` on the PATH, or `GREAT_DOCS` set to it), and snaps need
`rsvg-convert`.
"""
