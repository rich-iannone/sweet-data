"""The footer: Textual's, showing only the keys that fit whole."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.events import Resize
from textual.widget import Widget
from textual.widgets import Footer as TextualFooter


class Footer(TextualFooter):
    """A footer that shows as many keys as fit whole, rather than one cut off mid-word.

    The first keys stay, as bindings are listed in order of importance, and the command
    palette's key stays on the right."""

    def compose(self) -> ComposeResult:
        yield from super().compose()
        self.call_after_refresh(self._fit)

    def on_resize(self, event: Resize) -> None:
        self._fit()

    def _fit(self) -> None:
        palette = [w for w in self.children if w.has_class("-command-palette")]
        room = self.size.width - sum(self._width(w) for w in palette)
        fits = True
        for widget in self.children:
            if widget in palette:
                continue
            room -= self._width(widget)
            fits = fits and room >= 0
            widget.display = fits

    def _width(self, widget: Widget) -> int:
        styles = widget.styles
        content = widget.get_content_width(self.size, self.app.size)
        return content + styles.gutter.width + styles.margin.width


__all__ = ["Footer"]
