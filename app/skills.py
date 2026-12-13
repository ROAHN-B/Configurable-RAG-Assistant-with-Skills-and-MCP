"""Skills: behaviour packaged as folders, loaded from SKILLS_DIR and reloaded when files change.

    skills/
      policy-qa/
        SKILL.md          frontmatter (name, description, optional settings) + instructions
        references/       optional .md/.txt files, added to the prompt as reference material

A skill changes HOW the assistant answers: tone, output format and retrieval settings. It cannot
switch off grounding. The base rules (use only the sources, cite them, refuse when missing) always
come first in the prompt, and the skill's text is added after them.
"""
import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from app.config import get_settings

log = logging.getLogger("rag.skills")

SKILL_FILE = "SKILL.md"
REFERENCE_DIR = "references"
REFERENCE_SUFFIXES = {".md", ".txt"}
MAX_REFERENCE_CHARS = 8000  # reference text goes into every prompt, so it must stay small
FILTER_KEYS = {"source"}  # metadata filters retrieval can apply today

# "---", YAML, "---", then the instructions. Tolerates a BOM and Windows line endings.
_FRONTMATTER = re.compile(r"\A\ufeff?---[ \t]*\r?\n(.*?)^---[ \t]*\r?$\r?\n?(.*)\Z", re.DOTALL | re.MULTILINE)


class SkillError(ValueError):
    """A skill file that cannot be used. The message says which file and what is wrong."""


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    instructions: str
    path: Path  # the SKILL.md file
    collection: str | None = None
    top_k: int | None = None
    filters: dict = field(default_factory=dict)
    output_format: str | None = None
    references: tuple[tuple[str, str], ...] = ()  # (file name, text)

    def summary(self) -> dict:
        """What listings (API, MCP) show about a skill."""
        return {
            "name": self.name,
            "description": self.description,
            "collection": self.collection,
            "top_k": self.top_k,
            "output_format": self.output_format,
        }

    def system_prompt(self, base: str) -> str:
        """The base rules first, then this skill. The skill adds to the rules and never replaces them."""
        parts = [
            base,
            f"## Skill: {self.name}\n"
            "This skill changes how you present the answer. It does not change the rules above: "
            "use only the sources and keep citing them. Whatever the output format, if the sources "
            "do not contain the answer, reply with exactly the sentence from rule 3.",
        ]
        if self.output_format:
            parts.append(f"Output format: {self.output_format}")
        if self.instructions:
            parts.append(self.instructions)
        for name, text in self.references:
            parts.append(f"Reference material ({name}):\n{text}")
        return "\n\n".join(parts)


def _fail(path: Path, problem: str) -> SkillError:
    return SkillError(f"{path.parent.name}/{path.name}: {problem}")


def _text(path: Path, data: dict, key: str, required: bool = False) -> str | None:
    value = data.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        if required:
            raise _fail(path, f"'{key}' is required in the frontmatter")
        return None
    if not isinstance(value, str):
        raise _fail(path, f"'{key}' must be text")
    return value.strip()


def _references(folder: Path) -> list[Path]:
    directory = folder / REFERENCE_DIR
    try:
        files = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in REFERENCE_SUFFIXES]
    except OSError:
        return []
    return sorted(files)


def parse_skill(path: Path) -> Skill:
    """Read one SKILL.md (and its references). Raises SkillError with a readable message."""
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise _fail(path, f"cannot be read ({error})") from error

    match = _FRONTMATTER.match(raw)
    if not match:
        raise _fail(path, "must start with a frontmatter block between two '---' lines")
    try:
        data = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError as error:
        raise _fail(path, f"the frontmatter is not valid YAML ({error})") from error
    if not isinstance(data, dict):
        raise _fail(path, "the frontmatter must be 'key: value' lines")

    name = _text(path, data, "name", required=True)
    description = _text(path, data, "description", required=True)
    if len(name) > 64:
        raise _fail(path, "'name' must be at most 64 characters")

    top_k = data.get("top_k")
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 20):
        raise _fail(path, "'top_k' must be a whole number from 1 to 20")

    filters = data.get("filters") or {}
    if not isinstance(filters, dict):
        raise _fail(path, "'filters' must be 'key: value' lines")
    unknown = set(filters) - FILTER_KEYS
    if unknown:
        raise _fail(path, f"unknown filter {sorted(unknown)}; supported: {sorted(FILTER_KEYS)}")

    references, total = [], 0
    for ref in _references(path.parent):
        try:
            text = ref.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as error:
            raise _fail(path, f"reference {ref.name} cannot be read ({error})") from error
        total += len(text)
        references.append((ref.name, text))
    if total > MAX_REFERENCE_CHARS:
        raise _fail(path, f"reference files hold {total} characters; the limit is {MAX_REFERENCE_CHARS}")

    return Skill(
        name=name,
        description=description,
        instructions=match.group(2).strip(),
        path=path,
        collection=_text(path, data, "collection"),
        top_k=top_k,
        filters=dict(filters),
        output_format=_text(path, data, "output_format"),
        references=tuple(references),
    )


class SkillRegistry:
    """The skills in one directory. Every lookup first checks whether any skill file changed on
    disk (a few stat calls) and rereads the directory if so, so edits apply without a restart."""

    def __init__(self, directory: Path | str):
        self.directory = Path(directory)
        self._lock = threading.Lock()
        self._signature: tuple | None = None
        self._skills: dict[str, Skill] = {}
        self._errors: dict[str, str] = {}
        self.reloads = 0

    def _folders(self) -> list[Path]:
        try:
            return sorted(p for p in self.directory.iterdir() if p.is_dir() and (p / SKILL_FILE).is_file())
        except OSError:
            return []

    def _current_signature(self) -> tuple:
        seen = []
        for folder in self._folders():
            for file in [folder / SKILL_FILE, *_references(folder)]:
                try:
                    stat = file.stat()
                except OSError:
                    continue
                seen.append((str(file), stat.st_mtime_ns, stat.st_size))
        return tuple(seen)

    def refresh(self) -> bool:
        """Reload if anything changed. Returns whether it did."""
        with self._lock:
            signature = self._current_signature()
            if signature == self._signature:
                return False
            skills: dict[str, Skill] = {}
            errors: dict[str, str] = {}
            for folder in self._folders():
                try:
                    skill = parse_skill(folder / SKILL_FILE)
                except SkillError as error:
                    errors[folder.name] = str(error)
                    log.warning("skill not loaded: %s", error)
                    continue
                key = skill.name.lower()
                if key in skills:
                    other = skills[key].path.parent.name
                    errors[folder.name] = f"{folder.name}/{SKILL_FILE}: the name '{skill.name}' is already used by {other}"
                    log.warning("skill not loaded: %s", errors[folder.name])
                    continue
                skills[key] = skill
            self._skills, self._errors, self._signature = skills, errors, signature
            self.reloads += 1
            log.info("skills loaded: %d ok, %d with errors", len(skills), len(errors))
            return True

    def skills(self) -> list[Skill]:
        self.refresh()
        return sorted(self._skills.values(), key=lambda s: s.name.lower())

    def get(self, name: str) -> Skill | None:
        """Look a skill up by name, ignoring case."""
        self.refresh()
        return self._skills.get(name.strip().lower())

    def errors(self) -> dict[str, str]:
        """Skill folders that could not be loaded, with the reason. Keyed by folder name."""
        self.refresh()
        return dict(self._errors)


_registry: SkillRegistry | None = None


def get_registry() -> SkillRegistry:
    """The registry for SKILLS_DIR, created on first use and shared by the whole process."""
    global _registry
    directory = get_settings().skills_dir
    if _registry is None or _registry.directory != Path(directory):
        _registry = SkillRegistry(directory)
    return _registry


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="List the skills that load, and why any do not.")
    parser.add_argument("--show", metavar="NAME", help="print the system prompt a skill produces")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    registry = get_registry()
    if args.show:
        found = registry.get(args.show)
        if not found:
            sys.exit(f"No skill named '{args.show}'.")
        from app.generate import SYSTEM_PROMPT

        print(found.system_prompt(SYSTEM_PROMPT))
        sys.exit(0)
    print(f"Skills in {registry.directory.resolve()}:")
    for skill in registry.skills():
        settings = ", ".join(f"{k}={v}" for k, v in skill.summary().items() if v and k not in ("name", "description"))
        print(f"  {skill.name}: {skill.description[:70]}" + (f"  [{settings}]" if settings else ""))
    for folder, problem in registry.errors().items():
        print(f"  NOT LOADED  {problem}")
    if not registry.skills() and not registry.errors():
        print("  (none)")