"""The docs site: its config names real pages, its links and recordings exist, and the guides
cover every command, tool, key, and step."""

import inspect
import json
import re
import unicodedata
from pathlib import Path

import pytest
import yaml

from sweet.cli import main
from sweet.core.text_form import FORMS, TABLE_FORMS
from sweet.ui.viewer.commands import COMMANDS
from tools.keys import written

pytest.importorskip("mcp")  # (The docs describe the MCP tools: they're checked with the extras)
from sweet.session.mcp import PARAM_HELP, TOOLS, _for_readers  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
GUIDES = sorted((DOCS / "user_guide").glob("*.qmd"))
DEMOS = sorted((DOCS / "demos").rglob("*.qmd"))
CONFIG = yaml.safe_load((DOCS / "great-docs.yml").read_text())

LINK = re.compile(r"\]\(([^)\s]+?\.qmd)(#[^)]*)?\)")
BUNDLE = re.compile(r'(?:file|data-src)="(?:\.\./)*(assets/termshow/[^"]+)"')
PAGES = [*GUIDES, *DEMOS, DOCS / "index.qmd"]


def front_matter(path: Path) -> dict:
    text = path.read_text()
    assert text.startswith("---\n"), f"{path.name} has no front matter"
    return yaml.safe_load(text.split("---\n", 2)[1])


def cli_sections() -> dict[str, list[str]]:
    return {s["title"]: s["contents"] for s in CONFIG["cli"]["sections"]}


def test_guides_have_titles_sections_and_headings():
    for path in GUIDES:
        meta = front_matter(path)
        assert meta.get("guide-section"), f"{path.name} has no guide-section"
        assert meta.get("bread-crumbs") is False, path.name
        assert f"\n# {meta['title']}\n" in path.read_text(), (
            f"{path.name}'s heading isn't its title"
        )


def demos_section() -> dict:
    return next(s for s in CONFIG["sections"] if s["dir"] == "demos")


def test_nav_icons_name_entries():
    """Each sidebar icon is for a guide, a guide section, a demo, a group of demos, or a
    reference section, and each guide, demo, and section has one."""
    icons = CONFIG["nav_icons"]["sidebar"]
    guides = {front_matter(p)["title"] for p in GUIDES}
    sections = {front_matter(p)["guide-section"] for p in GUIDES}
    demos = {front_matter(p)["title"] for p in DEMOS} | {demos_section()["title"]}
    groups = set(demos_section()["dir_titles"].values())
    reference = (
        set(cli_sections())
        | set(CONFIG["mcp"]["categories"])
        | {r["title"] for r in CONFIG["reference"]}
    )
    assert set(icons) - (guides | sections | demos | groups | reference) == set()
    assert (guides | sections | demos | groups) - set(icons) == set()


def test_demos_have_titles_descriptions_and_headings():
    for path in DEMOS:
        meta, text = front_matter(path), path.read_text()
        name = str(path.relative_to(DOCS))
        assert meta.get("bread-crumbs") is False, name
        # The description is the page's summary, and the index's, where a backtick shows as is
        assert meta.get("description") and "`" not in meta["description"], name
        assert f"\n# {meta['title']}\n" in text, f"{name}'s heading isn't its title"
        if path.name != "index.qmd":
            assert "\n## What happens\n" in text and "\n## Read more\n" in text, name


def test_demo_groups_have_titles():
    """Each folder of demos is a group in the sidebar, named in `dir_titles` without its
    number."""
    folders = {p.parent.name for p in DEMOS if p.parent != DOCS / "demos"}
    titled = set(demos_section()["dir_titles"])
    assert {re.sub(r"^\d+-", "", folder) for folder in folders} == titled


CARD = re.compile(
    r'::: \{\.sw-demo data-src="\.\./(assets/termshow/[^"]+)"\}\n\[([^\]]+)\]\(([^)]+)\)'
)


def test_demos_index_has_a_card_for_each_demo():
    """The index has a card for each demo: its page's title, linked to it, with the page's first
    recording, and the player above the cards starts at the first."""
    index = DOCS / "demos/index.qmd"
    text = index.read_text()
    cards = CARD.findall(text)
    assert sorted(index.parent / link for _, _, link in cards) == [p for p in DEMOS if p != index]
    for bundle, title, link in cards:
        page = index.parent / link
        assert front_matter(page)["title"] == title, link
        assert BUNDLE.search(page.read_text()).group(1) == bundle, link
    kiosk = re.search(r"::: \{\.sw-kiosk\}\n\{\{< termshow file=\"([^\"]+)\"", text)
    assert kiosk and kiosk.group(1) == cards[0][0]


def test_demo_posters_are_in_their_recordings():
    """A poster is the second the player shows before it plays, so it's in the recording."""
    players = re.compile(r'file="(assets/termshow/[^"]+)"[^}]*?poster="([^"]+)"')
    for path in DEMOS:
        for bundle, poster in players.findall(path.read_text()):
            duration = json.loads((DOCS / bundle).read_text())["duration"]
            assert 0 <= float(poster) < duration, f"{path.relative_to(DOCS)}: {poster}"


def test_tags_have_icons():
    icons = CONFIG["tags"]["icons"]
    for path in GUIDES:
        for tag in front_matter(path).get("tags", []):
            assert tag in icons, f"{path.name}'s tag {tag!r} has no icon"


def test_cli_sections_cover_every_command():
    listed = [name for contents in cli_sections().values() for name in contents]
    assert len(listed) == len(set(listed)), "A command is in more than one section"
    commands = {name for name, command in main.commands.items() if not command.hidden}
    assert set(listed) == commands


def test_cli_help_has_no_tags():
    """The CLI reference shows each option's help as Markdown, where `<name>` reads as an HTML
    tag and disappears: write a placeholder as click does, `NAME`."""
    tagged = [
        f"{name} {param.name}"
        for name, command in main.commands.items()
        for param in command.params
        if re.search(r"<[A-Za-z]", getattr(param, "help", None) or "")
    ]
    assert tagged == []


def test_cli_summaries_are_plain_text():
    """The CLI reference's index shows each command's summary as prose, where Pandoc's smart
    punctuation makes the `--` of `--json` an en dash, and `<name>` reads as an HTML tag."""
    marked = [
        name
        for name, command in main.commands.items()
        if re.search(r"--|<[A-Za-z]", command.get_short_help_str(200))
    ]
    assert marked == []


def test_cli_examples_close_the_help():
    """Click rewraps a paragraph unless it starts with `\\b`, and the CLI reference shows as
    examples only what follows an `Examples:` line: so each command's examples come last, under
    `\\b` and `Examples:`, and no command line is anywhere else (where both would run it into
    the prose)."""
    commands = [("sweet", main)]
    for name, command in main.commands.items():
        commands.append((name, command))
        commands += [(f"{name} {sub}", c) for sub, c in getattr(command, "commands", {}).items()]
    misplaced = []
    for name, command in commands:
        help_text = inspect.cleandoc(command.help or "")
        prose, _, examples = help_text.partition("\b\nExamples:\n")
        if examples and not all(line.startswith("    ") for line in examples.splitlines()):
            misplaced.append(f"{name}: something after its examples")
        if "\b" in prose or re.search(r"^\s*(?:\S+ \| )?sweet\b", prose, flags=re.MULTILINE):
            misplaced.append(f"{name}: a command line outside its examples")
    assert misplaced == []


def test_mcp_categories_cover_every_tool():
    listed = [name for tools in CONFIG["mcp"]["categories"].values() for name in tools]
    assert len(listed) == len(set(listed)), "A tool is in more than one category"
    assert set(listed) == {tool.name for tool in TOOLS}


def test_mcp_reference_describes_every_parameter():
    """The reference reads the tools through `_for_readers`, which describes each parameter the
    tool's own schema leaves to its description, and names only parameters there are."""
    for tool in TOOLS:
        properties = tool.input_schema["properties"]
        assert set(PARAM_HELP.get(tool.name, {})) - set(properties) == set(), tool.name
        shown = _for_readers(tool).input_schema["properties"]
        assert [name for name, p in shown.items() if not p.get("description")] == [], tool.name
        prose = re.sub(r"`[^`]*`", "", _for_readers(tool).description)
        assert not re.search(r"<[A-Za-z]", prose), tool.name
        # Great Docs ends a tool's summary at its first ". "
        assert not re.search(r"\b(?:e\.g|i\.e|etc|vs)\.\s", prose), tool.name


def _link_ok(page: Path, target: str) -> bool:
    if (page.parent / target).exists():
        return True
    resolved = (page.parent / target).resolve()
    try:
        parts = resolved.relative_to(DOCS).parts
    except ValueError:
        return False
    commands = {name.replace("-", "_") for name in main.commands}
    tools = {tool.name for tool in TOOLS}
    match parts:
        case ("skills.qmd",):
            return "skill" in CONFIG
        case ("reference", "index.qmd") | ("reference", "Workspace.qmd"):
            return True
        case ("reference", "cli", name):
            return name.removesuffix(".qmd") in commands | {"index", "sweet"}
        case ("reference", "mcp", name):
            return name.removesuffix(".qmd") in tools | {"index"}
    return False


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(DOCS)))
def test_links_go_to_pages(page):
    broken = [m.group(1) for m in LINK.finditer(page.read_text()) if not _link_ok(page, m.group(1))]
    assert broken == []


def _slug(label: str) -> str:
    """A chapter's label as a link names it, as Great Docs' player reads it: its text, without
    the marks of its keys and code, lowercase, with a `-` between words."""
    text = unicodedata.normalize("NFKD", CODE.sub(r"\1", label))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return re.sub(r"[\W_]+", "-", text).strip("-")


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(DOCS)))
def test_chapter_links_go_to_chapters(page):
    """A link to a moment of a recording (`02-big-data.qmd#chapter=...`) names a chapter of the
    page's first recording (or of the one in the element with the link's `player=` id), by its
    label or its number."""
    broken = []
    for m in LINK.finditer(page.read_text()):
        params = dict(
            part.split("=", 1) for part in (m.group(2) or "#").lstrip("#").split("&") if "=" in part
        )
        if "chapter" not in params:
            continue
        text = (page.parent / m.group(1)).read_text()
        if "player" in params:
            text = text[text.index(f'id="{params["player"]}"') :]
        found = BUNDLE.search(text)
        chapters = json.loads((DOCS / found.group(1)).read_text())["chapters"] if found else []
        chapter = params["chapter"]
        if chapter.isdigit():
            ok = 1 <= int(chapter) <= len(chapters)
        else:
            ok = any(_slug(c["label"]) == _slug(chapter) for c in chapters)
        if not ok:
            broken.append(f"{m.group(1)}#chapter={chapter}")
    assert broken == []


SPLIT_LINK = re.compile(r"\[[^\]\[\n]*\n[^\]\[\n]*\]\(")


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(DOCS)))
def test_link_text_is_on_one_line(page):
    """Great Docs points a link at the page's published name (`13-inspector-and-overview.qmd`
    is published as `inspector-and-overview.html`) only when the link's text is on one line."""
    text = re.sub(r"```.*?```", "", page.read_text(), flags=re.DOTALL)
    text = re.sub(r"`[^`\n]*`", "code", text)
    assert [m.group(0) for m in SPLIT_LINK.finditer(text)] == []


def test_recordings_exist_and_are_used():
    used = {m.group(1) for page in PAGES for m in BUNDLE.finditer(page.read_text())}
    bundles = {f"assets/termshow/{p.name}" for p in (DOCS / "assets/termshow").glob("*.json")}
    assert used - bundles == set(), "A page plays a recording that isn't there"
    assert bundles - used == set(), "A recording no page plays"


#: The recordings' scripts, and the scenes (`demos/docs-*.yml`, and the launch video's take)
#: with the prefix of their names
SCRIPTS = sorted((ROOT / "tools/docs/recordings").glob("*.termshow.yml"))
SCENES = [
    (script.get("prefix", ""), scene)
    for path in [*sorted((ROOT / "demos").glob("docs-*.yml")), ROOT / "tools/launch/video.yml"]
    for script in [yaml.safe_load(path.read_text())]
    for scene in script["scenes"]
]


def test_recordings_have_sources():
    """Each recording is made by `python -m tools.docs`: from a script, or a scene (which
    `tools.demo` records, like the agent scenes)."""
    scenes = {prefix + scene["id"] for prefix, scene in SCENES if scene.get("player", True)}
    scripts = {
        p.name.removesuffix(".termshow.yml")
        for p in SCRIPTS
        if yaml.safe_load(p.read_text()).get("player", True)
    }
    made = {
        bundle.name.removesuffix(".termshow.json")
        for bundle in (DOCS / "assets/termshow").glob("*.json")
    }
    assert made - (scenes | scripts) == set(), "A recording no script or scene makes"
    assert (scenes | scripts) - made == set(), "A script or scene not recorded"


#: An image on a page: its alt text, its path from `docs/`, and its `{.lightbox`
IMAGE = re.compile(r"!\[([^\]\n]*)\]\((?:\.\./)*([^)\s]+)\)(\{\.lightbox\b)?")


OUTPUTS = yaml.safe_load((ROOT / "tools/docs/outputs.yml").read_text())["outputs"]


def test_stills_exist_and_are_used():
    """A still is a picture of a recording, made with it (named in its script's `stills:`), or
    of a scene's step (with a `still:` name: an SVG, or a PNG of the HTML view's page), and an
    output is a file Sweet writes (`tools/docs/outputs.yml`): each one made is in
    `assets/stills/` or `assets/outputs/`, and on a page."""
    made = (
        {
            f"assets/stills/{script.name.removesuffix('.termshow.yml')}-{still['name']}.svg"
            for script in SCRIPTS
            for still in yaml.safe_load(script.read_text()).get("stills", [])
        }
        | {
            f"assets/stills/{prefix}{scene['id']}-{step['still']}."
            + ("png" if step.get("browser") else "svg")
            for prefix, scene in SCENES
            for step in scene.get("steps", [])
            if isinstance(step.get("still"), str)
        }
        | {f"assets/outputs/{output['name']}" for output in OUTPUTS}
    )
    shown = {m.group(2) for page in PAGES for m in IMAGE.finditer(page.read_text())}
    files = {
        f"assets/{folder}/{p.name}"
        for folder in ("stills", "outputs")
        for p in (DOCS / "assets" / folder).glob("*")
    }
    assert shown - files == set(), "A page shows an image that isn't a still or an output"
    assert files - made == set(), "A still or output nothing makes"
    assert made - shown == set(), "A still or output no page shows"


#: Most a still or an output can weigh, and a page's stills, outputs, and recordings together
STILL_MOST, PAGE_MOST = 400_000, 4_000_000


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(DOCS)))
def test_pages_are_light_enough(page):
    """A page loads its pictures and recordings, so each is kept small, and so are they all."""
    text = page.read_text()
    images = {m.group(2) for m in IMAGE.finditer(text)}
    heavy = [name for name in images if (DOCS / name).stat().st_size > STILL_MOST]
    assert heavy == []
    # (The demos page's cards aren't counted: each is fetched as the one before it plays)
    used = images | {m.group(1) for m in BUNDLE.finditer(CARD.sub("", text))}
    assert sum((DOCS / name).stat().st_size for name in used) <= PAGE_MOST


#: A set of pictures Great Docs' lightbox shows as one: a gallery, or a before and after
SET = re.compile(r"^::: \{\.lightbox-(?:gallery|compare)\b.*?^:::$", re.MULTILINE | re.DOTALL)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(DOCS)))
def test_stills_are_described_and_enlarge(page):
    """A still's alt text says what's on screen, and it opens in the lightbox, where it's big
    enough to read (and its caption says what to notice): with `{.lightbox}`, or in a gallery
    or a before and after, which are."""
    text = page.read_text()
    sets = [m.span() for m in SET.finditer(text)]
    undescribed = [m.group(0) for m in IMAGE.finditer(text) if not m.group(1).strip()]
    alone = [
        m.group(0)
        for m in IMAGE.finditer(text)
        if not m.group(3) and not any(start < m.start() < end for start, end in sets)
    ]
    assert undescribed == [] and alone == []


#: A still's numbered markers, as JSON between single quotes
MARKERS = re.compile(r"annotations='([^']*)'")


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(DOCS)))
def test_markers_are_on_their_stills(page):
    """A still's markers are JSON the lightbox reads (between single quotes, so their text
    has no apostrophe), numbered from 1, each at a place on the still (in percent)."""
    for m in MARKERS.finditer(page.read_text()):
        markers = json.loads(m.group(1))
        assert [marker["label"] for marker in markers] == [
            str(n) for n in range(1, len(markers) + 1)
        ]
        assert all(0 <= marker["x"] <= 100 and 0 <= marker["y"] <= 100 for marker in markers)


def test_keys_page_has_every_key():
    text = (DOCS / "user_guide/52-keys.qmd").read_text()
    missing = [
        f"{command.id}: {key}"
        for command in COMMANDS
        if command.key
        for key in command.key.split(",")
        if f"`{written(key)}`{{.key}}" not in text
    ]
    assert missing == []


#: A key that can only be a key: a named one, a combination, or a modifier alone
NAMED_KEY = re.compile(
    r"(?:(?:Ctrl|Shift|Alt|Cmd)\+)*(?:Enter|Esc|Tab|Space|Backspace|Delete|Home|End|Page Up"
    r"|Page Down|F\d{1,2}|[←↑→↓])|(?:(?:Ctrl|Shift|Alt|Cmd)\+)+\S|Ctrl|Shift|Alt|Cmd"
)
CODE = re.compile(r"(?<![`\\])`([^`\n]+)`(?!`)(\{[^}\n]*\})?")
FENCE = re.compile(r"\s*(`{3,}|~{3,})")
HTML_CODE = re.compile(r"<code>([^<\n]+)</code>")


def _prose(page: Path):
    """A page's lines outside its fenced code, with their numbers."""
    fence = None
    for n, line in enumerate(page.read_text().split("\n"), 1):
        if m := FENCE.match(line):
            mark = m.group(1)
            if fence is None:
                fence = mark
            elif mark[0] == fence[0] and len(mark) >= len(fence) and not line.strip()[len(mark) :]:
                fence = None
        elif fence is None:
            yield n, line


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(DOCS)))
def test_keys_are_written_as_keys(page):
    """A key to press is `Ctrl+P`{.key}, which Great Docs draws as keys: every named key and
    combination, and whatever is in a table's Key column (but the keys of a JSON object,
    in a table of what they mean)."""
    unmarked, columns = [], None
    for n, line in _prose(page):
        cells = line.split("|") if line.lstrip().startswith("|") else None
        if cells is None:
            columns = None
        elif columns is None:
            headers = [cell.strip() for cell in cells]
            columns = {i for i, h in enumerate(headers) if h == "Key" and "Means" not in headers}
        for m in CODE.finditer(line):
            in_column = cells is not None and line[: m.start()].count("|") in columns
            if (NAMED_KEY.fullmatch(m.group(1)) or in_column) and m.group(2) != "{.key}":
                unmarked.append(f"{n}: {m.group(0)}")
        # (In raw HTML, as the homepage's cards are, a key is drawn as the `{.key}` would be)
        unmarked += [
            f"{n}: {m.group(0)}"
            for m in HTML_CODE.finditer(line)
            if NAMED_KEY.fullmatch(m.group(1))
        ]
    assert unmarked == []


def test_recordings_press_keys_by_name():
    """A recording presses a key by its name (`key: shift+right`), not as the characters it
    sends, which the keycast below the screen doesn't show (and can't name)."""
    typed = [
        f"{script.name}: {step['type']!r}"
        for script in SCRIPTS
        for step in yaml.safe_load(script.read_text())["steps"]
        if isinstance(step, dict) and "\x1b" in str(step.get("type", ""))
    ]
    assert typed == []


#: A named key or a combination, as a word of a chapter's label
LABEL_KEY = re.compile(rf"(?<![\w+])(?:{NAMED_KEY.pattern})(?![\w+])")


def test_chapters_write_keys_as_keys():
    """A chapter's label marks its keys as `Ctrl+P`{.key}, which the player draws as keys."""
    bare = [
        f"{bundle.name}: {chapter['label']}"
        for bundle in sorted((DOCS / "assets/termshow").glob("*.json"))
        for chapter in json.loads(bundle.read_text()).get("chapters", [])
        if LABEL_KEY.search(CODE.sub("", chapter["label"]))
    ]
    assert bare == []


def test_steps_as_lines_has_every_verb():
    text = (DOCS / "user_guide/21-steps-as-lines.qmd").read_text()
    assert [verb for verb in FORMS if f"<td><code>{verb}</code></td>" not in text] == []


def test_tables_has_every_table_verb():
    text = (DOCS / "user_guide/27-tables.qmd").read_text()
    assert [verb for verb in TABLE_FORMS if f"<td><code>{verb}</code></td>" not in text] == []
