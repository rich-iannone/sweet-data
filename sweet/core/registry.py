"""Named registries: the extension seams for step types, readers, writers, and the rest.

Built-in components register themselves through the same API that plugins use (through
`sweet.plugin`), so the plugin surface is exercised from day one. A registry knows who
registered each name: Sweet (no one), or the plugin that was loading (unless Sweet's own
code registered it, as a module of Sweet's a plugin imports does). The plugins load when
a registry is first read (`sweet.core.plugins`), so anything that looks a name up sees them.
"""

from __future__ import annotations

import sys
import weakref
from collections.abc import Callable, Iterator
from typing import Any, Generic, TypeVar

T = TypeVar("T")

#: Every registry, so a plugin's registrations can be found (and taken back) in all of them
REGISTRIES: weakref.WeakSet[Registry[Any]] = weakref.WeakSet()

#: Whether the plugins have loaded: a registry's first read loads them (`sweet.core.plugins`
#: sets this)
loaded = False

#: The plugin that's loading: what's registered while it loads is its (but what Sweet's
#: own modules register then is Sweet's)
loading: str | None = None


def _ready() -> None:
    """Load the plugins, if they haven't been (a registry's read calls this first)."""
    if not loaded:
        from sweet.core import plugins

        plugins.load()


class Registry(Generic[T]):
    """A name -> object mapping with decorator-based registration.

    Examples:
        >>> READERS = Registry("reader")
        >>> @READERS.register("csv")
        ... def read_csv(path): ...
        >>> READERS.get("csv")
    """

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, T] = {}
        # (Who registered each name, if it was a plugin; and what a plugin replaced, to
        # put back when the plugin's taken away)
        self._owners: dict[str, str] = {}
        self._replaced: dict[str, tuple[T, str | None]] = {}
        REGISTRIES.add(self)

    def register(
        self, name: str, obj: T | None = None, *, replace: bool = False, owner: str | None = None
    ):
        """Register `obj` under `name`, or return a decorator if `obj` is omitted.

        `owner` is the plugin it's from (by default, the plugin that's loading, if one is
        and this isn't Sweet's own code).

        Raises:
            ValueError: If `name` is already registered and `replace` is False.
        """
        by = owner
        if by is None and loading is not None:
            caller = sys._getframe(1).f_globals.get("__name__") or ""
            by = None if caller.partition(".")[0] == "sweet" else loading

        def _register(item: T) -> T:
            if name in self._items:
                if not replace:
                    raise ValueError(
                        f"{self.kind} '{name}' is already registered{self._by(name)}"
                    )
                if by and name not in self._replaced and self._owners.get(name) != by:
                    self._replaced[name] = (self._items[name], self._owners.get(name))
            self._items[name] = item
            if by:
                self._owners[name] = by
            else:
                self._owners.pop(name, None)
            return item

        if obj is not None:
            return _register(obj)
        return _register

    def _by(self, name: str) -> str:
        owner = self._owners.get(name)
        return f" (by the plugin '{owner}')" if owner else ""

    def unregister(self, name: str) -> None:
        """Remove a registration (no-op if absent)."""
        self._items.pop(name, None)
        self._owners.pop(name, None)
        self._replaced.pop(name, None)

    def unregister_owner(self, owner: str) -> list[str]:
        """Take away everything `owner` (a plugin) registered, putting back what it replaced;
        returns the names it had."""
        names = [name for name, by in self._owners.items() if by == owner]
        for name in names:
            del self._items[name]
            del self._owners[name]
            if name in self._replaced:
                item, by = self._replaced.pop(name)
                self._items[name] = item
                if by:
                    self._owners[name] = by
        return names

    def owner(self, name: str) -> str | None:
        """The plugin that registered `name`, or None if it's Sweet's own (or unknown)."""
        return self._owners.get(name)

    def owned(self) -> dict[str, str]:
        """Each name a plugin registered, with the plugin's name."""
        _ready()
        return dict(self._owners)

    def get(self, name: str) -> T:
        """Look up a registered object.

        Raises:
            KeyError: With the list of known names, if `name` is not registered.
        """
        _ready()
        try:
            return self._items[name]
        except KeyError:
            known = ", ".join(sorted(self._items)) or "(none)"
            raise KeyError(f"Unknown {self.kind} '{name}'. Known: {known}") from None

    def find(self, predicate: Callable[[str, T], bool]) -> tuple[str, T] | None:
        """Return the first (name, obj) pair matching `predicate`, if any."""
        _ready()
        for name, item in self._items.items():
            if predicate(name, item):
                return name, item
        return None

    def names(self) -> list[str]:
        _ready()
        return list(self._items)

    def __contains__(self, name: object) -> bool:
        _ready()
        return name in self._items

    def __iter__(self) -> Iterator[str]:
        _ready()
        return iter(self._items)

    def __len__(self) -> int:
        _ready()
        return len(self._items)
