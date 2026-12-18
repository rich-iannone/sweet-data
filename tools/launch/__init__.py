"""A release's launch GIF: a card with the version, then clips of the real viewer.

    uv run --with fonttools --with brotli python -m tools.launch 0.4.0 [--captures FILE]

Records the scenes in `scenes.yml` (as `tools.readme` records the README's), draws each as an
animated SVG in the README's dark theme, and draws the card: the README's hero with the
version over it. Each frame is one of them paused at its time in Chrome (through nokap), and
ffmpeg makes the frames into `sweet-<version>.gif` and `sweet-<version>.mp4` in
`demos/out/launch/` (gitignored), for the release page and posts rather than the repo.
"""
