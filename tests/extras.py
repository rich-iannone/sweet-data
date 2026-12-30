"""Marks for tests that need one of Sweet's extras (`pip install 'sweet-data[mcp]'`, say):
where it isn't installed (as in CI's job without them), they skip, and the rest run."""

from importlib.util import find_spec

import pytest


def needs(module: str, extra: str) -> pytest.MarkDecorator:
    """Skips a test (or a class of them) where `module`, from the `extra`, isn't installed."""
    missing = find_spec(module) is None
    return pytest.mark.skipif(missing, reason=f"needs the {extra} extra ({module})")


needs_mcp = needs("mcp", "mcp")
needs_web = needs("textual_serve", "web")
