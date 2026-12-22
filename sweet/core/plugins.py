"""Plugins: packages that add to Sweet, found by their entry points and loaded on first use.

A plugin is a package with an entry point in the `sweet.plugins` group, in its
`pyproject.toml`:

    [project.entry-points."sweet.plugins"]
    geo = "sweet_geo"

Sweet imports each one the first time a registry is read (a step's type looked up, the
readers listed, ...), so installing the package is all it takes. What a plugin registers as
it's imported (with `sweet.plugin`'s decorators) is its: `sweet plugins list` says who adds
what, and a pipeline that uses a plugin's steps (or reads a file with its reader) names the
plugin in its `requires:`, so a Sweet without it says what to install.

A plugin that fails to load is left out, and why is kept: `sweet plugins list` and
`sweet plugins doctor` say, and the viewer says it didn't load. Whatever it registered
before it failed is taken back. A plugin says which Sweets it works with as a dependency of
its package (`sweet-data>=0.31`): one that needs another Sweet isn't imported.
`SWEET_PLUGINS=0` loads none.

Some plugins come with Sweet (`BUILTINS`, in `sweet.builtins`): they're written with the
same API, load first (with `SWEET_PLUGINS=0`, too), and a pipeline that uses one needs only
Sweet.
"""

from __future__ import annotations

import importlib
import os
import re
import sys
import threading
import traceback
import types
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

from . import registry
from .steps import StepError

#: The entry point group plugins are found by
GROUP = "sweet.plugins"

#: The plugins that come with Sweet: {name: module}
BUILTINS = {
    "huggingface": "sweet.builtins.huggingface",
    "kaggle": "sweet.builtins.kaggle",
}

#: What each registry's things are called in a plugin's list (by the registry's kind)
WHAT = {
    "step type": "steps",
    "reader": "readers",
    "source": "sources",
    "writer": "writers",
    "exporter": "exporters",
    "panel": "panels",
    "stream source": "stream sources",
    "renderer": "renderers",
    "table step type": "table steps",
    "command": "commands",
}

_LOCK = threading.RLock()
_PLUGINS: dict[str, Plugin] = {}
_EPS: list[metadata.EntryPoint] | None = None
_BUSY = False

_SWEET_DIR = str(Path(__file__).resolve().parent.parent)


@dataclass
class Plugin:
    """An installed plugin: its entry point, its package, and how loading it went.

    Attributes:
        name: The entry point's name (what the plugin's called).
        target: What the entry point names: a module, or a function to call
            (`sweet_geo:register`).
        dist: The package it's in, if it's installed as one.
        version: That package's version.
        state: "loaded", "failed", or "off" (`SWEET_PLUGINS=0`).
        error: Why it failed to load.
        where: The file and line in the plugin it failed at.
        hint: What to do about it.
        builtin: Whether it comes with Sweet (`BUILTINS`).
    """

    name: str
    target: str
    dist: str | None = None
    version: str | None = None
    state: str = "off"
    error: str = ""
    where: str = ""
    hint: str = ""
    builtin: bool = False

    @property
    def loaded(self) -> bool:
        return self.state == "loaded"

    def adds(self) -> dict[str, list[str]]:
        """What the plugin registered: {what (as `WHAT` says): names}."""
        out: dict[str, list[str]] = {}
        order = list(WHAT)
        rank = {kind: i for i, kind in enumerate(order)}
        for reg in sorted(registry.REGISTRIES, key=lambda r: rank.get(r.kind, len(order))):
            names = [n for n, by in reg._owners.items() if by == self.name]
            if names:
                out[WHAT.get(reg.kind, reg.kind + "s")] = names
        return out

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": self.name,
            "target": self.target,
            "package": self.dist,
            "version": self.version,
            "state": self.state,
            "adds": self.adds(),
        }
        if self.builtin:
            d["builtin"] = True
        for key in ("error", "where", "hint"):
            if getattr(self, key):
                d[key] = getattr(self, key)
        return d


def enabled() -> bool:
    """Whether plugins load (`SWEET_PLUGINS=0` turns them off)."""
    return os.environ.get("SWEET_PLUGINS", "1").strip().lower() not in ("0", "false", "no", "off")


def entry_points() -> list[metadata.EntryPoint]:
    """The installed plugins' entry points (found once, until `reset`)."""
    global _EPS
    if _EPS is None:
        _EPS = sorted(metadata.entry_points(group=GROUP), key=lambda ep: ep.name)
    return _EPS


def load() -> list[Plugin]:
    """Load Sweet's own plugins and the installed ones, once: what each registers as it's
    imported is its.

    A registry's first read calls this, so it needn't be called; it returns the plugins,
    loaded or not.
    """
    global _BUSY
    if registry.loaded or _importing_sweet():
        return list(_PLUGINS.values())
    with _LOCK:  # (Another thread waits for the plugins; this one, loading them, doesn't)
        if registry.loaded or _BUSY:
            return list(_PLUGINS.values())
        _BUSY = True
        try:
            _PLUGINS.clear()
            for name, module in BUILTINS.items():
                _PLUGINS[name] = _load_builtin(name, module)
            for ep in entry_points():
                plugin = _plugin(ep)
                if plugin.name in _PLUGINS:
                    plugin.name = f"{plugin.name} ({plugin.dist})"
                    plugin.state = "failed"
                    plugin.error = f"Another plugin is called '{ep.name}' too"
                    plugin.hint = "Uninstall one of them"
                elif enabled():
                    _load_one(ep, plugin)
                _PLUGINS[plugin.name] = plugin
            registry.loaded = True
        finally:
            _BUSY = False
    return list(_PLUGINS.values())


def plugins() -> list[Plugin]:
    """The installed plugins (loading them, if they haven't been)."""
    return load()


def get(name: str) -> Plugin | None:
    load()
    return _PLUGINS.get(name)


def failed() -> list[Plugin]:
    """The plugins that didn't load."""
    return [p for p in load() if p.state == "failed"]


def owner_of(module: str) -> str | None:
    """The plugin a module is part of: the one whose entry point is in its package, else the
    one loading, else (outside Sweet) the module's package. None for Sweet's own."""
    top = module.partition(".")[0]
    if top == "sweet":
        # (One of Sweet's plugins is its, even imported before the plugins load)
        builtin = next((n for n, m in BUILTINS.items() if m == module), None)
        return builtin or registry.loading
    try:
        eps = entry_points()
    except Exception:
        eps = []
    for ep in eps:
        if ep.module.partition(".")[0] == top:
            return ep.name
    return registry.loading or top


def reset() -> None:
    """Take back what the plugins registered, and forget them (and their modules), so the
    next registry read finds and loads them again (Sweet's own are reloaded). (For tests.)"""
    global _EPS
    with _LOCK:
        names = set(_PLUGINS) | {ep.name for ep in _EPS or []} | set(BUILTINS)
        for reg in list(registry.REGISTRIES):
            for name in names:
                reg.unregister_owner(name)
        for ep in _EPS or []:
            top = ep.module.partition(".")[0]
            if top != "sweet":
                for module in [m for m in sys.modules if m == top or m.startswith(top + ".")]:
                    del sys.modules[module]
        _PLUGINS.clear()
        _EPS = None
        registry.loaded = False


# -----------------------------------------------------------------------------
# Loading one
# -----------------------------------------------------------------------------


def _plugin(ep: metadata.EntryPoint) -> Plugin:
    dist = getattr(ep, "dist", None)
    return Plugin(
        name=ep.name,
        target=ep.value,
        dist=dist.metadata["Name"] if dist is not None else None,
        version=dist.version if dist is not None else None,
    )


def _load_builtin(name: str, module: str) -> Plugin:
    from sweet import __version__

    plugin = Plugin(name, module, "sweet-data", __version__, state="loaded", builtin=True)
    registry.loading = name
    try:
        imported = sys.modules.get(module)
        if imported is None:
            importlib.import_module(module)
        elif not any(name in reg._owners.values() for reg in registry.REGISTRIES):
            importlib.reload(imported)  # (What it registered was taken back by `reset`)
    except Exception as e:
        for reg in list(registry.REGISTRIES):
            reg.unregister_owner(name)
        plugin.state = "failed"
        plugin.error = _first_line(e)
        plugin.where = _where(e)
        plugin.hint = "It's a bug in Sweet: please report it"
    finally:
        registry.loading = None
    return plugin


def _load_one(ep: metadata.EntryPoint, plugin: Plugin) -> None:
    problem = _sweet_mismatch(ep)
    if problem:
        plugin.state, (plugin.error, plugin.hint) = "failed", problem
        return
    registry.loading = plugin.name
    try:
        target = ep.load()
        if callable(target) and not isinstance(target, types.ModuleType):
            target()
    except (Exception, SystemExit) as e:
        for reg in list(registry.REGISTRIES):
            reg.unregister_owner(plugin.name)
        plugin.state = "failed"
        plugin.error = _first_line(e)
        plugin.where = _where(e)
        plugin.hint = _hint(e, ep)
    else:
        plugin.state = "loaded"
    finally:
        registry.loading = None


def _importing_sweet() -> bool:
    """Whether one of Sweet's modules is still being imported (and read a registry as it
    was): plugins import Sweet, so they're loaded once it's whole."""
    for name, module in list(sys.modules.items()):
        if name == "sweet" or name.startswith("sweet."):
            if getattr(getattr(module, "__spec__", None), "_initializing", False):
                return True
    return False


def _first_line(error: BaseException) -> str:
    # (A syntax error's file and line are said where it failed)
    text = error.msg if isinstance(error, SyntaxError) and error.msg else str(error)
    text = text.strip().split("\n")[0].strip()
    return f"{type(error).__name__}: {text}" if text else type(error).__name__


def _where(error: BaseException) -> str:
    """The last place in the plugin's own code (not Sweet's, or Python's) the error went
    through, as file:line."""
    frames = traceback.extract_tb(error.__traceback__)
    if isinstance(error, SyntaxError) and error.filename:
        return f"{error.filename}:{error.lineno}"
    for frame in reversed(frames):
        file = frame.filename
        if file.startswith("<") or file.startswith(_SWEET_DIR) or "importlib" in file:
            continue
        return f"{file}:{frame.lineno}"
    return ""


def _hint(error: BaseException, ep: metadata.EntryPoint) -> str:
    dist = getattr(ep, "dist", None)
    name = dist.metadata["Name"] if dist is not None else ep.name
    if isinstance(error, ModuleNotFoundError) and error.name:
        missing = error.name.partition(".")[0]
        if missing == ep.module.partition(".")[0]:
            return f"Its module isn't there: reinstall it (pip install --force-reinstall {name})"
        needs = [r for r in _requirements(dist) if not _installed(r.name)]
        if needs:
            return "Install what it needs: pip install " + " ".join(
                _quote(str(r.name) + str(r.specifier)) for r in needs
            )
        return f"It imports {missing}, which isn't installed (nor listed in what {name} needs)"
    if isinstance(error, ImportError) and getattr(error, "name", None) == "sweet.plugin":
        return "It uses a newer Sweet's plugin API: pip install -U sweet-data"
    message = str(error)
    if "is already registered" in message:
        if "(by the plugin" in message:
            return "Two plugins use the same name: uninstall one, or ask for one to rename it"
        return "The name is one of Sweet's own: the plugin has to call it something else"
    return f"It's a bug in {name}: tell its author"


def _sweet_mismatch(ep: metadata.EntryPoint) -> tuple[str, str] | None:
    """(why, hint) if the plugin's package needs another version of Sweet than this."""
    from sweet import __version__

    if __version__ == "0+unknown":
        return None
    for req in _requirements(getattr(ep, "dist", None)):
        if _canonical(req.name) != "sweet-data" or not req.specifier:
            continue
        if not req.specifier.contains(_release(__version__), prereleases=True):
            return (
                f"It needs sweet-data{req.specifier}, and this is {__version__}",
                f"pip install 'sweet-data{req.specifier}' (or a version of the plugin that "
                "works with this Sweet)",
            )
    return None


def _requirements(dist: metadata.Distribution | None) -> list[Any]:
    """What a package needs (leaving out its extras' needs, and others' platforms')."""
    from packaging.requirements import InvalidRequirement, Requirement

    out = []
    for text in (dist.requires or []) if dist is not None else []:
        try:
            req = Requirement(text)
        except InvalidRequirement:
            continue
        if req.marker is not None and not req.marker.evaluate({"extra": ""}):
            continue
        out.append(req)
    return out


def _installed(name: str) -> bool:
    try:
        metadata.version(name)
    except metadata.PackageNotFoundError:
        return False
    return True


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _release(version: str) -> str:
    """A version as its release: a development build of Sweet (0.31.dev12) is the release
    it's leading up to (0.31)."""
    from packaging.version import InvalidVersion, Version

    try:
        v = Version(version)
    except InvalidVersion:
        return version
    return v.base_version if v.is_devrelease else version


def _quote(text: str) -> str:
    return f"'{text}'" if re.search(r"[<>=!~;, ]", text) else text


# -----------------------------------------------------------------------------
# What a pipeline needs
# -----------------------------------------------------------------------------


def requires_of(kinds: list[str], formats: list[str]) -> dict[str, str]:
    """The packages of the plugins that add these step kinds and source formats, with the
    versions installed as the least they need ({package: ">=version"})."""
    from .io import READERS
    from .steps import STEP_TYPES
    from .table_sets import SOURCES

    load()
    out: dict[str, str] = {}
    owners = [STEP_TYPES.owner(k) for k in kinds]
    owners += [SOURCES.owner(f) if f in SOURCES else READERS.owner(f) for f in formats]
    for owner in owners:
        plugin = _PLUGINS.get(owner or "")
        if plugin and plugin.dist and plugin.version and not plugin.builtin:
            out[plugin.dist] = f">={plugin.version}"
    return out


def check_requires(requires: Any) -> None:
    """Make sure the packages a pipeline needs (its `requires:`) are here, at versions it
    can use, and their plugins loaded.

    Raises:
        StepError: Saying what to install (or that a plugin's installed but didn't load).
    """
    if not requires:
        return
    if not isinstance(requires, dict):
        raise StepError(
            "A pipeline's requires: maps each package it needs to its versions "
            "(sweet-geo: '>=0.2')"
        )
    load()
    need, broken = [], []
    for name, versions in requires.items():
        spec = _specifier(str(name), versions)
        try:
            have = metadata.version(str(name))
        except metadata.PackageNotFoundError:
            need.append(f"{name}{spec}")
            continue
        if _canonical(str(name)) == "sweet-data":
            have = _release(have)
        if not spec.contains(have, prereleases=True):
            need.append(f"{name}{spec}")
            continue
        for plugin in _PLUGINS.values():
            if plugin.dist and _canonical(plugin.dist) == _canonical(str(name)):
                if not plugin.loaded:
                    broken.append(plugin)
    if need:
        which = ", ".join(need)
        raise StepError(
            f"The pipeline needs {which}, which {'is' if len(need) == 1 else 'are'}n't "
            f"installed here. Install with: pip install {' '.join(_quote(n) for n in need)}"
        )
    for plugin in broken:
        if plugin.state == "off":
            raise StepError(
                f"The pipeline needs the plugin {plugin.name} ({plugin.dist}), and plugins "
                "are off (SWEET_PLUGINS=0)"
            )
        raise StepError(
            f"The pipeline needs the plugin {plugin.name} ({plugin.dist}), which is installed "
            f"but didn't load: {plugin.error}. `sweet plugins doctor` says more."
        )


def _specifier(name: str, versions: Any) -> Any:
    from packaging.specifiers import InvalidSpecifier, SpecifierSet

    text = "" if versions is None else str(versions).strip()
    if text in ("", "*"):
        return SpecifierSet()
    if re.fullmatch(r"\d[\w.+!-]*", text):
        text = f">={text}"  # (A version alone is the least it needs)
    try:
        return SpecifierSet(text)
    except InvalidSpecifier:
        raise StepError(
            f"The pipeline's requires: says {name} '{versions}', which isn't a version range "
            "(like '>=0.2' or '>=0.2,<1')"
        ) from None


# -----------------------------------------------------------------------------
# The doctor
# -----------------------------------------------------------------------------


@dataclass
class Checkup:
    """What `sweet plugins doctor` found about a plugin: problems (it can't do what it
    should) and notes (it can, mostly)."""

    plugin: Plugin
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {**self.plugin.to_dict(), "problems": self.problems, "notes": self.notes}


def doctor() -> list[Checkup]:
    """Each installed plugin, checked: why it didn't load, or what's wrong with what it
    added (a step type that can't run, an example line that doesn't read, a missing
    dependency, ...)."""
    return [check(plugin) for plugin in load()]


def check(plugin: Plugin) -> Checkup:
    from .io import READERS
    from .steps import STEP_TYPES, StepType

    found = Checkup(plugin)
    ep = None
    if not plugin.builtin:
        ep = next((e for e in entry_points() if e.name == plugin.name), None)
    dist = getattr(ep, "dist", None)
    for req in _requirements(dist):
        if not _installed(req.name):
            found.problems.append(
                f"It needs {req.name}{req.specifier}, which isn't installed "
                f"(pip install {_quote(str(req.name) + str(req.specifier))})"
            )
    if plugin.builtin and plugin.loaded:
        # (What one of Sweet's plugins needs, Sweet has as an extra)
        module = sys.modules.get(plugin.target)
        missing = [n for n in getattr(module, "NEEDS", ()) if not _installed(n)]
        if missing:
            found.notes.append(
                f"It needs {', '.join(missing)}, which isn't installed: pip install "
                f"'sweet-data[{module.EXTRA}]'"
            )
    if plugin.state == "off":
        found.notes.append("Plugins are off (SWEET_PLUGINS=0)")
        return found
    if plugin.state == "failed":
        where = f" (at {plugin.where})" if plugin.where else ""
        found.problems.insert(0, f"It didn't load: {plugin.error}{where}")
        return found
    insides = _insides(ep) if ep is not None else []
    if insides:
        found.notes.append(
            f"It uses Sweet's insides ({', '.join(insides)}), not only sweet.plugin: they "
            "change as Sweet does, so it may break with a new Sweet"
        )
    adds = plugin.adds()
    if not adds:
        found.problems.append(
            f"It adds nothing: importing {plugin.target} registered no step type, reader, "
            "source, writer, exporter, panel, stream source, or command (with sweet.plugin's "
            "decorators)"
        )
    for kind in adds.get("steps", []):
        step_type = STEP_TYPES.get(kind)
        cls = type(step_type)
        if cls.apply is StepType.apply:
            found.problems.append(f"Its step type '{kind}' has no apply(), so it can't run")
        if cls.to_polars is StepType.to_polars and (
            cls.to_polars_statements is StepType.to_polars_statements
        ):
            found.notes.append(
                f"Its step type '{kind}' has no Polars code (to_polars()), so a pipeline "
                "with it can't be written as a script"
            )
        if step_type.example:
            found.problems += _example_problems(kind, step_type.example)
    first: dict[str, str] = {}
    for name in READERS.names():
        reader = READERS.get(name)
        for ext in reader.extensions:
            first.setdefault(ext, name)
    for name in adds.get("readers", []):
        for ext in READERS.get(name).extensions:
            if first.get(ext) != name:
                by = READERS.owner(first[ext])
                whose = f"the plugin {by}'s" if by else "Sweet's"
                found.notes.append(
                    f"Its reader '{name}' reads {ext} files, as {whose} {first[ext]} reader "
                    "does first: it reads them only when asked for by name"
                )
    return found


def _insides(ep: metadata.EntryPoint) -> list[str]:
    """The modules of Sweet's (other than its API: `sweet.plugin`, and what `sweet` has) that
    the plugin's modules import, or import from."""
    import sweet
    from sweet import plugin as api

    top = ep.module.partition(".")[0]
    if top == "sweet":
        return []
    public = {id(v) for v in vars(api).values()}
    public |= {id(getattr(sweet, n)) for n in sweet.__all__ if hasattr(sweet, n)}
    used = set()
    for name, module in list(sys.modules.items()):
        if module is None or not (name == top or name.startswith(top + ".")):
            continue
        for value in list(vars(module).values()):
            if isinstance(value, types.ModuleType):
                origin = value.__name__
            elif id(value) in public:
                continue
            else:
                origin = getattr(value, "__module__", None)
            if isinstance(origin, str) and origin.startswith("sweet.") and origin != "sweet.plugin":
                used.add(origin)
    return sorted(used)


def _example_problems(kind: str, example: str) -> list[str]:
    from .text_form import parse_step

    try:
        step = parse_step(example)
    except StepError as e:
        # (Its "Write it like" would be the example that doesn't read)
        said = str(e).removesuffix(f" Write it like: {example}")
        return [f"Its step type '{kind}' has an example that doesn't read: {said}"]
    if step.kind != kind:
        return [f"Its step type '{kind}' has an example that's a '{step.kind}' step: {example}"]
    return []


def check_pipeline(data: dict[str, Any]) -> list[str]:
    """What's missing for a pipeline (its dict form) to run here: the packages its
    `requires:` names, and the plugins its steps are from."""
    from .steps import STEP_TYPES
    from .text_form import verb_of

    problems = []
    try:
        check_requires(data.get("requires"))
    except StepError as e:
        problems.append(str(e))
    for i, step in enumerate(data.get("steps") or [], 1):
        if isinstance(step, str):
            kind = verb_of(step)
        elif isinstance(step, dict):
            kind = step.get("kind") or verb_of(str(step.get("do") or ""))
        else:
            continue
        if kind and kind not in STEP_TYPES and not _known_verb(kind):
            problems.append(
                f"Step {i} is a '{kind}' step, which neither Sweet nor an installed plugin has"
            )
    return problems


def _known_verb(verb: str) -> bool:
    from .text_form import FORMS, TABLE_FORMS

    return verb in FORMS or verb in TABLE_FORMS
