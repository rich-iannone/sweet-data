"""Keys as the guide writes them (its Keys page has `Ctrl+P`, `Esc`, `Page Down`, `Shift+↑`):
the one table for the docs' recordings, the demos, and the test that checks the Keys page."""

from __future__ import annotations

#: Keys (by the names Textual and Termshow give them) not written as their name, capitalized
NAMES = {
    "escape": "Esc", "pageup": "Page Up", "pagedown": "Page Down",
    "up": "↑", "down": "↓", "left": "←", "right": "→",
    "plus": "+", "minus": "-", "equals_sign": "=", "slash": "/", "colon": ":",
    "exclamation_mark": "!", "less_than_sign": "<", "greater_than_sign": ">",
    "left_square_bracket": "[", "right_square_bracket": "]", "number_sign": "#",
    "circumflex_accent": "^", "question_mark": "?",
}  # fmt: skip


def written(key: str) -> str:
    """A key, like `ctrl+p`, `pagedown`, or `shift+up`, as the guide writes it: `Ctrl+P`,
    `Page Down`, `Shift+↑`. A letter keeps its case, but not after a modifier, as on a key cap."""
    *modifiers, name = key.split("+")
    name = NAMES.get(name, name if len(name) == 1 else name.capitalize())
    if modifiers and len(name) == 1:
        name = name.upper()
    return "+".join([*(m.capitalize() for m in modifiers), name])
