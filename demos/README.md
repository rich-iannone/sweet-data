# Demos

Each round of work gets a demo script here that shows what's new. The recorder drives the
real viewer headlessly, and writes a page with a player per scene and an annotated still
per captioned step. A scene with `compare: true` is also recorded from the script's `base`
(usually `main`), so its stills show before and after.

```sh
uv run python -m tools.demo demos/r1-look.yml --open   # the page
uv run python -m tools.demo demos/r1-look.yml --png    # and each still as a PNG
```

Output goes to `demos/out/<script>/` (gitignored): `index.html` is self-contained, and
`stills/*.png` are ready for a PR description. PNGs need nokap and Chrome.

`data.py` writes the tables the scenes open. The script format is documented in
`tools/demo/__init__.py`. The player is Great Docs' Termshow, vendored in
`tools/demo/player/` (see its NOTICE.md).
