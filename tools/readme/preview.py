"""Preview the README as GitHub shows it, with the figures from this checkout.

    uv run --with multimark --with nokap python -m tools.readme.preview [--base REF] [--png]

The README's figures are linked from `main` on raw.githubusercontent.com (PyPI shows the
README too, and needs absolute links), so until a change is merged GitHub shows the figures
on `main`. This writes `index.html` with the working tree's README and figures, styled like
GitHub's (light or dark, with the system), and with `--base REF` also `base.html` with the
README and its figures at REF. With `--png`, also full-page screenshots of each, in light
and dark.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Callable
from html import unescape
from pathlib import Path

from ..demo.__main__ import ROOT

OUT = ROOT / "demos" / "out" / "readme" / "preview"
RAW = "https://raw.githubusercontent.com/rich-iannone/sweet-data/main/"

CSS = """
:root { color-scheme: light dark; --fg: #1f2328; --muted: #59636e; --bg: #fff;
  --border: #d1d9e0; --code: #f6f8fa; --link: #0969da; }
@media (prefers-color-scheme: dark) { :root { --fg: #f0f6fc; --muted: #9198a1;
  --bg: #0d1117; --border: #3d444d; --code: #151b23; --link: #4493f8; } }
body { margin: 0; background: var(--bg); color: var(--fg);
  font: 16px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica,
  Arial, sans-serif; }
article { max-width: 832px; margin: 0 auto; padding: 32px; }
h1, h2, h3 { font-weight: 600; line-height: 1.25; margin: 24px 0 16px; }
h1, h2 { padding-bottom: .3em; border-bottom: 1px solid var(--border); }
h1 { font-size: 2em; } h2 { font-size: 1.5em; } h3 { font-size: 1.25em; }
p, ul, ol, table, pre { margin: 0 0 16px; }
ul, ol { padding-left: 2em; }
a { color: var(--link); text-decoration: none; }
a:hover { text-decoration: underline; }
img { max-width: 100%; box-sizing: content-box; }
code { font: 85% ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
  background: rgba(129, 139, 152, .15); padding: .2em .4em; border-radius: 6px; }
pre { background: var(--code); padding: 16px; border-radius: 6px; overflow: auto;
  line-height: 1.45; }
pre code { background: none; padding: 0; font-size: 85%; }
table { border-collapse: collapse; display: block; width: max-content; max-width: 100%;
  overflow: auto; }
th, td { padding: 6px 13px; border: 1px solid var(--border); }
th { font-weight: 600; }
tr:nth-child(2n) { background: var(--code); }
"""


def _slug(heading: str) -> str:
    """GitHub's anchor for a heading."""
    text = unescape(re.sub(r"<[^>]+>", "", heading)).strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def _at(ref: str, folder: Path) -> Callable[[str], Path]:
    """Where a file in the repository is, as it was at `ref` (copied into `folder`)."""

    def local(path: str) -> Path:
        shown = subprocess.run(
            ["git", "show", f"{ref}:{path}"], cwd=ROOT, capture_output=True, check=True
        )
        target = folder / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(shown.stdout)
        return target

    return local


def page(markdown: str, title: str, local: Callable[[str], Path] = ROOT.joinpath) -> str:
    """The README as GitHub shows it, with its images (linked from `main`, or relative to
    the README) from `local(path)`."""
    from multimark import markdown_to_html

    body = markdown_to_html(
        markdown,
        unsafe=True,
        extensions=["table", "strikethrough", "autolink", "tasklist", "tagfilter"],
    )
    body = re.sub(
        rf'\b(src|srcset)="(?:{re.escape(RAW)}|(?!https?:|file:|data:|#))([^"]+)"',
        lambda m: f'{m[1]}="{local(m[2]).as_uri()}"',
        body,
    )
    body = re.sub(
        r"<h([1-6])>(.*?)</h\1>",
        lambda m: f'<h{m[1]} id="{_slug(m[2])}">{m[2]}</h{m[1]}>',
        body,
    )
    return (
        f'<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{title}</title>\n<style>{CSS}</style>\n</head>\n"
        f"<body>\n<article>\n{body}</article>\n</body>\n</html>\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m tools.readme.preview", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--base", help="also preview the README at this git ref")
    parser.add_argument("--png", action="store_true", help="also take screenshots")
    parser.add_argument("--out", type=Path, default=OUT, help=f"where to write (default {OUT})")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    pages = {"index": page((ROOT / "README.md").read_text(), "README")}
    if args.base:
        old = subprocess.run(
            ["git", "show", f"{args.base}:README.md"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        pages["base"] = page(old, f"README at {args.base}", _at(args.base, args.out / "base"))
    for name, html in pages.items():
        (args.out / f"{name}.html").write_text(html)
        print(f"Wrote {args.out / name}.html", file=sys.stderr)
    if args.png:
        import nokap

        for name in pages:
            for scheme in ("light", "dark"):
                # Taken partway through the figures' animations, as a visitor first sees them
                nokap.webshot(
                    args.out / f"{name}.html",
                    args.out / f"{name}.{scheme}.png",
                    selector="article",
                    vwidth=1012,
                    vheight=900,
                    color_scheme=scheme,
                    delay=9,
                )
                print(f"Wrote {args.out / name}.{scheme}.png", file=sys.stderr)


if __name__ == "__main__":
    main()
