"""The README's figures, drawn from Sweet itself.

The animated figures are scenes (`scenes.yml`) recorded from the real viewer with the demo
recorder (`tools.demo`), on made-up but realistic data (`data.py`), and drawn as SVGs that
play the recording with CSS animation: what's on screen, when, is what the viewer showed.
The hero is Sweet's logo (`logo.py`, which also draws the logo's files). Each figure comes
in a light and a dark version, for GitHub's color schemes.

Run: `uv run --with fonttools --with brotli python -m tools.readme [--png DIR]`.
"""
