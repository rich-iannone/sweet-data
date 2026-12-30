"""A release's launch GIF: a card with the version, then clips of the real viewer. Or, with
`--video`, the video: one take of an agent beside Sweet, between two cards.

    uv run --with fonttools --with brotli python -m tools.launch 0.4.0 [--captures FILE]
    uv run --with fonttools --with brotli python -m tools.launch 1.0.0 --video

Records the scenes in `scenes.yml` (as `tools.readme` records the README's), draws each as an
animated SVG in the README's dark theme, and draws the card: the README's hero with the
version over it. Each frame is one of them paused at its time in Chrome (through nokap), and
ffmpeg makes the frames into `sweet-<version>.gif` and `sweet-<version>.mp4` in
`demos/out/launch/` (gitignored), for the release page and posts rather than the repo.

The video's take is `video.yml`'s, recorded in Rex: the scripted agent in one pane and Sweet in
the other, for about 75 seconds. The card plays in before it and shows again after, settled,
with the script's `footnote`; ffmpeg makes `sweet-<version>-video.mp4`, 1920 by 1080. The docs
site plays the take as a Termshow bundle (`python -m tools.docs video`).
"""
