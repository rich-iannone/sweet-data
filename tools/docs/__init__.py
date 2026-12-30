"""What the docs site shows that a build can't make: its terminal recordings, their stills, the
files Sweet writes that it shows, and its logo.

The site (`docs/`: `great-docs.yml`, `index.qmd`, and `user_guide/`) is built by Great Docs,
with Quarto 2 (`q2`) rendering it. The build plays terminal recordings with Termshow, and
doesn't run Sweet, so they're made here and committed, as Termshow bundles and SVGs:

    uv run python -m tools.docs logo              # docs/assets/hero.{light,dark}.svg
    uv run python -m tools.docs record [NAME...]  # docs/assets/termshow/NAME.termshow.json,
                                                  # and docs/assets/stills/NAME-*.svg
    uv run python -m tools.docs export [NAME...]  # the same, from the kept recordings
    uv run python -m tools.docs scenes [FILE...]  # the scenes in demos/docs-*.yml, as bundles
                                                  # and stills
    uv run python -m tools.docs agents            # the agent scenes (demos/docs-agents.yml)
    uv run python -m tools.docs video             # the launch video's take, as a bundle
    uv run python -m tools.docs outputs [NAME...] # docs/assets/outputs/NAME, from outputs.yml

`record` runs each script in `recordings/` (a Termshow script, `NAME.termshow.yml`) in a new
shell in a real terminal, with this checkout's `sweet` first on the PATH, in a fresh folder.
Besides Termshow's own keys, a script can have:

    files:      the sample tables it needs (from `demos/docs_data.py`), and files from the
                repository by their paths (like `examples/sensor_feed.py`)
    write:      more files for the folder, by name, with their text
    clipboard:  what the clipboard has in it to paste
    plugins:    plugins' packages among its `files` (folders with a pyproject.toml and src/,
                like the sample sweet-geo), installed as `pip install -e` would: on the
                shell's PYTHONPATH, each with a dist-info, so Sweet finds them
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

`scenes` records what a real terminal's recording can't show with `tools.demo` (see
`tools/demo/__init__.py`): the agent scenes (`demos/docs-agents.yml`, an agent beside the viewer,
in a scratch Rex session), and the views (`demos/docs-views.yml`): the panels' PNGs, the HTML
view's page, and the plugins' panels. A scene file's `prefix:` starts its scenes' names, as
`agent-` does the agent scenes'. Each scene's bundle is published as
docs/assets/termshow/PREFIXSCENE.termshow.json (but a scene's with `player: false`), and each
of its steps with a `still:` name as docs/assets/stills/PREFIXSCENE-name.svg, drawn as
`tools.demo` draws its stills (with the PNGs on screen, and the highlights), or for a step with
`browser:`, the HTML view's page, as PREFIXSCENE-name.png. `agents` is `scenes` of the agent
scenes alone, and `video` of the launch video's take (`tools/launch/video.yml`, published as
`video-take`: the same take as the video's MP4, played on the site). With `--snap`,
`tools.demo` writes its stills as PNGs too, in `demos/out/`.

`outputs` runs the commands in `outputs.yml` and keeps the files they write, which a page shows
as a picture: a plot that `sweet run -o` saves, a table that `sweet do -o` does, a table
saved for Word, drawn by LibreOffice (`soffice`, and `pdftoppm`), and with `shot:`, a picture of
a page the commands wrote, like a marimo notebook exported as HTML (by `uvx`, with this
checkout, `$SWEET_ROOT`, for one that imports Sweet).

These need Great Docs (`great-docs` on the PATH, or `GREAT_DOCS` set to it), and snaps need
`rsvg-convert`. A plugin's panel needs its library: `uv sync --group docs-assets` has them all.
"""
