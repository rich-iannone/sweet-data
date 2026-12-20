"""The rules panel: the data quality rules a sheet is checked against (`Workspace.set_rules`),
beside the grid. It says which hold and which fail on the data in view (as a preview leaves
it, while there's one), and what the change previewed does to them. In a terminal that shows
images, the rules are Pointblank's report of them, as a PNG (`sweet.ui.viewer.images`).

The app checks the rules and makes the report (`RulesPanel.show`); the functions here say
what the panel, the topbar, the steps panel, and a proposal's toast show of them.
"""

from __future__ import annotations

from typing import Any

from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import Static

from ...core.display import format_value
from ...core.rule_report import title as rules_title  # noqa: F401 (The panel's title)
from ...core.rules import CHANGES, Rule, RuleChange, Violation
from .markup import escape
from .steps_panel import KeyHints

#: How a rule that fails shows, by its severity: its mark, and its color
MARKS = {"error": ("✗", "$error"), "warning": ("⚠", "$warning"), "info": ("ℹ", "$text-muted")}
#: The colors of `rules_summary`'s kinds, in Rich's styles (for the steps panel)
COLORS = {"error": "red", "warning": "yellow", "success": "green"}
#: Failing values a rule shows, at most, and the characters of each
SAMPLES, SAMPLE_WIDTH = 3, 24

#: What the panel says of a sheet without rules
NO_RULES = (
    "No rules yet.\n\n"
    "[b]Ctrl+P[/b] › Load rules… checks the sheet against a YAML file of them, as "
    "[b]sweet FILE --rules RULES.yaml[/b] does. Each rule is a column and a check, like "
    "[i]revenue > 0[/i] or [i]not_null[/i].\n\n"
    "[dim]Then a preview says what its change does to them, and accepting one that breaks "
    "an error rule asks first.[/dim]"
)


def kind_of_change(change: RuleChange) -> str:
    """How bad a change to a rule is: "error" if it breaks an error rule (or makes one fail
    more), "warning" if it harms another, else "success"."""
    return "error" if change.blocks else "warning" if change.harms else "success"


def rules_summary(changes: list[RuleChange] | None) -> tuple[str, str] | None:
    """What a change does to the rules, in a few words, and how bad it is (`kind_of_change`
    of its worst): its worst change first, like "✗ breaks revenue positive, and 1 more".
    None for a change that does nothing to them."""
    if not changes:
        return None
    first = sorted(changes, key=lambda c: (not c.blocks, not c.harms))[0]
    text = f"{CHANGES[first.change]} {first.change} {first.rule.name}"
    if len(changes) > 1:
        text += f", and {len(changes) - 1} more"
    return text, kind_of_change(first)


def summary_markup(changes: list[RuleChange] | None) -> str:
    """`rules_summary` as markup, in its color ("" for none)."""
    summary = rules_summary(changes)
    if summary is None:
        return ""
    text, kind = summary
    return f"[${kind}]{escape(text)}[/]"


def change_text(changes: list[RuleChange] | None) -> str:
    """What the change previewed does to the rules, a line for each it changes, as markup
    ("" with no change previewed: None)."""
    if changes is None:
        return ""
    lines = ["[b]The change previewed[/b]"]
    if not changes:
        lines.append("[dim]changes none of them[/dim]")
    lines += [f"[${kind_of_change(c)}]{escape(c.text())}[/]" for c in changes]
    if any(c.blocks for c in changes):
        lines.append("[dim]It breaks an error rule, so a asks before it accepts it[/dim]")
    return "\n".join(lines)


def rules_text(rules: list[Rule], violations: list[Violation | None]) -> str:
    """The rules, a line for each (its mark, its name, and the rows that fail it), with its
    check (unless its name says it) and some of its failing values, or why it fails for the
    whole table, under it: as markup."""
    if not rules:
        return NO_RULES
    lines = []
    for rule, violation in zip(rules, violations):
        check = rule.check.strip()
        detail = [check] if check and check not in rule.name else []
        if violation is None:
            lines.append(f"[$success]✓[/] {escape(rule.name)}")
        else:
            mark, color = MARKS.get(violation.severity, MARKS["error"])
            rows = violation.failing_rows
            what = "fails" if not rows else "1 row fails" if rows == 1 else f"{rows:,} rows fail"
            lines.append(
                f"[{color}]{mark}[/] [b]{escape(rule.name)}[/b]  [{color}]{what}[/] "
                f"[dim]({violation.severity})[/dim]"
            )
            if violation.sample_values:
                values = [_sample(v) for v in violation.sample_values[:SAMPLES]]
                detail.append("e.g. " + ", ".join(values))
            elif not rows:
                detail.append(violation.message)
        if detail:
            lines.append(f"  [dim]{escape(' · '.join(detail))}[/dim]")
    return "\n".join(lines)


def _sample(value: Any) -> str:
    text = format_value(value)
    return text if len(text) <= SAMPLE_WIDTH else text[: SAMPLE_WIDTH - 1] + "…"


class RulesPanel(VerticalScroll):
    """The sheet's rules beside the grid: which hold and which fail, and what the change
    previewed does to them. The app checks them (`show`); the panel shows them in text, or,
    in a terminal that shows images, as a PNG of their Pointblank report."""

    #: Smallest width beside the grid, and the most it takes: in text, it takes `TEXT_WIDTH`
    #: (the app sizes the panel by `WIDTH`), and as an image, the report's width
    MIN_WIDTH = 36
    MAX_WIDTH = 100
    TEXT_WIDTH = 52
    #: Columns the border, the padding, and a scrollbar take
    CHROME = 5

    DEFAULT_CSS = """
    RulesPanel {
        width: 52;
        border-left: tall $panel-lighten-1;
        padding: 0 1;
        background: $panel;
    }
    RulesPanel.hidden { display: none; }
    RulesPanel.-drawer { dock: right; border-left: none; }
    RulesPanel #rules-title {
        text-style: bold; color: $accent; text-wrap: nowrap; text-overflow: ellipsis;
    }
    RulesPanel #rules-note { color: $text-muted; margin-bottom: 1; }
    RulesPanel #rules-change { margin-bottom: 1; }
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.WIDTH = self.TEXT_WIDTH
        self._png: bytes | None = None  # The report as a PNG, when it's shown as one
        self._room = 0  # Content width the report was last drawn at

    def compose(self) -> ComposeResult:
        yield Static("Rules", id="rules-title", markup=False)
        yield KeyHints([], id="rules-note")
        yield Static("", id="rules-change")
        yield Static("", id="rules-text")

    @property
    def shows_image(self) -> bool:
        """Whether the rules are shown as their report's PNG (else they're in text)."""
        return self._png is not None

    def show(
        self,
        title: str,
        hints: list[str],
        change: str = "",
        text: str = "",
        png: bytes | None = None,
    ) -> None:
        """Show `title` and `hints` over `change` (what the change previewed does to the
        rules) and the rules: `text`, or, if given, `png`, their report as a PNG. (`change`
        and `text` are markup.)"""
        from ...core.renderers import png_size
        from .images import fit

        self._png = png
        self.query_one("#rules-title", Static).update(title)
        self.query_one("#rules-note", KeyHints).set_hints(hints)
        shown = self.query_one("#rules-change", Static)
        shown.update(change)
        shown.display = bool(change)
        self.query_one("#rules-text", Static).update(text)
        width = self.TEXT_WIDTH
        if png is not None:
            width = fit(*png_size(png), self.MAX_WIDTH - self.CHROME)[0] + self.CHROME
        self.WIDTH = min(max(width, self.MIN_WIDTH), self.MAX_WIDTH)
        self._draw()

    def _draw(self) -> None:
        from .images import show_png

        self._room = self.scrollable_content_region.width
        room = (self._room or self.WIDTH - self.CHROME) if self._png is not None else 0
        self.query_one("#rules-text", Static).display = not room
        show_png(self, self._png, room, "rules-image")

    def on_resize(self) -> None:
        if self._png is not None and self.scrollable_content_region.width != self._room:
            self._draw()
