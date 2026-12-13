import os
import time

import pytest

from app.skills import MAX_REFERENCE_CHARS, SkillError, SkillRegistry, parse_skill

GOOD = """---
name: policy-qa
description: Answer questions about company policy.
collection: handbook
top_k: 4
filters:
  source: policy.pdf
output_format: Short answer, then a bullet list of conditions.
---
Quote the policy wording closely.
"""


def write(root, folder, text, name="SKILL.md"):
    path = root / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def touch_later(path):
    """Make the file look modified even on filesystems with coarse timestamps."""
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))


def test_parse_reads_every_field(tmp_path):
    skill = parse_skill(write(tmp_path, "policy-qa", GOOD))
    assert (skill.name, skill.collection, skill.top_k) == ("policy-qa", "handbook", 4)
    assert skill.filters == {"source": "policy.pdf"}
    assert skill.output_format.startswith("Short answer")
    assert skill.instructions == "Quote the policy wording closely."
    assert skill.summary()["top_k"] == 4


def test_only_name_and_description_are_required(tmp_path):
    skill = parse_skill(write(tmp_path, "x", "---\nname: x\ndescription: d\n---\n"))
    assert (skill.collection, skill.top_k, skill.filters, skill.instructions) == (None, None, {}, "")


def test_accepts_bom_windows_line_endings_and_unknown_keys(tmp_path):
    text = "\ufeff---\r\nname: x\r\ndescription: d\r\nallowed-tools: Read\r\n---\r\nBody\r\n"
    skill = parse_skill(write(tmp_path, "x", text))
    assert skill.name == "x" and skill.instructions == "Body"


def test_multiline_description(tmp_path):
    text = "---\nname: x\ndescription: >\n  First part\n  second part\n---\nBody"
    assert parse_skill(write(tmp_path, "x", text)).description == "First part second part"


@pytest.mark.parametrize(
    "text, problem",
    [
        ("name: x\ndescription: d\n", "frontmatter"),
        ("---\ndescription: d\n---\n", "'name' is required"),
        ("---\nname: x\n---\n", "'description' is required"),
        ("---\nname: x\ndescription: \"  \"\n---\n", "'description' is required"),
        ("---\nname: [unclosed\ndescription: d\n---\n", "not valid YAML"),
        ("---\njust text\n---\n", "key: value"),
        ("---\nname: x\ndescription: d\ntop_k: 0\n---\n", "'top_k'"),
        ("---\nname: x\ndescription: d\ntop_k: many\n---\n", "'top_k'"),
        ("---\nname: x\ndescription: d\nfilters:\n  author: me\n---\n", "unknown filter"),
        ("---\nname: x\ndescription: d\nfilters: yes\n---\n", "'filters'"),
        (f"---\nname: {'a' * 65}\ndescription: d\n---\n", "64 characters"),
    ],
)
def test_bad_files_give_a_message_naming_the_file(tmp_path, text, problem):
    with pytest.raises(SkillError) as error:
        parse_skill(write(tmp_path, "bad", text))
    assert problem in str(error.value) and "bad/SKILL.md" in str(error.value)


def test_binary_file_is_an_error_not_a_crash(tmp_path):
    path = tmp_path / "bad" / "SKILL.md"
    path.parent.mkdir()
    path.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(SkillError):
        parse_skill(path)


def test_references_are_added_to_the_prompt(tmp_path):
    write(tmp_path, "x", "---\nname: x\ndescription: d\n---\nBe brief.")
    write(tmp_path, "x/references", "Glossary: SLA means service level agreement.", name="glossary.md")
    write(tmp_path, "x/references", "ignored", name="image.png")
    skill = parse_skill(tmp_path / "x" / "SKILL.md")
    assert [name for name, _ in skill.references] == ["glossary.md"]
    assert "SLA means service level agreement" in skill.system_prompt("BASE")


def test_oversized_references_are_rejected(tmp_path):
    write(tmp_path, "x", "---\nname: x\ndescription: d\n---\n")
    write(tmp_path, "x/references", "a" * (MAX_REFERENCE_CHARS + 1), name="big.md")
    with pytest.raises(SkillError, match="limit"):
        parse_skill(tmp_path / "x" / "SKILL.md")


def test_system_prompt_keeps_the_base_rules_first(tmp_path):
    skill = parse_skill(write(tmp_path, "policy-qa", GOOD))
    prompt = skill.system_prompt("BASE RULES")
    assert prompt.startswith("BASE RULES")
    assert prompt.index("BASE RULES") < prompt.index("Skill: policy-qa") < prompt.index("Quote the policy")
    assert "does not change the rules above" in prompt
    assert "Output format: Short answer" in prompt


def test_registry_lists_and_finds_skills_ignoring_case(tmp_path):
    write(tmp_path, "b", "---\nname: Beta\ndescription: d\n---\n")
    write(tmp_path, "a", "---\nname: alpha\ndescription: d\n---\n")
    registry = SkillRegistry(tmp_path)
    assert [s.name for s in registry.skills()] == ["alpha", "Beta"]
    assert registry.get("BETA").name == "Beta"
    assert registry.get("missing") is None


def test_a_bad_skill_is_reported_and_the_others_still_load(tmp_path):
    write(tmp_path, "good", "---\nname: good\ndescription: d\n---\n")
    write(tmp_path, "bad", "no frontmatter")
    registry = SkillRegistry(tmp_path)
    assert [s.name for s in registry.skills()] == ["good"]
    assert "bad/SKILL.md" in registry.errors()["bad"]


def test_duplicate_names_keep_the_first_and_report_the_second(tmp_path):
    write(tmp_path, "one", "---\nname: same\ndescription: first\n---\n")
    write(tmp_path, "two", "---\nname: Same\ndescription: second\n---\n")
    registry = SkillRegistry(tmp_path)
    assert registry.get("same").description == "first"
    assert "already used by one" in registry.errors()["two"]


def test_missing_directory_and_folders_without_a_skill_file_are_fine(tmp_path):
    assert SkillRegistry(tmp_path / "nope").skills() == []
    (tmp_path / "notes").mkdir()
    (tmp_path / "stray.txt").write_text("x")
    registry = SkillRegistry(tmp_path)
    assert registry.skills() == [] and registry.errors() == {}


def test_nothing_is_reread_while_files_are_unchanged(tmp_path):
    write(tmp_path, "a", "---\nname: a\ndescription: d\n---\n")
    registry = SkillRegistry(tmp_path)
    registry.skills(), registry.get("a"), registry.errors()
    assert registry.reloads == 1


def test_hot_reload_adds_edits_breaks_and_removes(tmp_path):
    registry = SkillRegistry(tmp_path)
    assert registry.skills() == []

    path = write(tmp_path, "a", "---\nname: a\ndescription: first\n---\nv1")
    assert registry.get("a").instructions == "v1"  # added

    write(tmp_path, "a", "---\nname: a\ndescription: second\n---\nversion two")
    touch_later(path)
    assert registry.get("a").description == "second"  # edited

    write(tmp_path, "a", "oops, no frontmatter")
    touch_later(path)
    assert registry.get("a") is None and "a" in registry.errors()  # broken: reported, not served

    write(tmp_path, "a", "---\nname: a\ndescription: fixed\n---\n")
    touch_later(path)
    assert registry.get("a").description == "fixed" and registry.errors() == {}  # repaired

    path.unlink()
    path.parent.rmdir()
    assert registry.skills() == []  # removed


def test_editing_a_reference_file_reloads_the_skill(tmp_path):
    write(tmp_path, "a", "---\nname: a\ndescription: d\n---\n")
    ref = write(tmp_path, "a/references", "old", name="r.md")
    registry = SkillRegistry(tmp_path)
    assert registry.get("a").references == (("r.md", "old"),)
    write(tmp_path, "a/references", "new text", name="r.md")
    touch_later(ref)
    assert registry.get("a").references == (("r.md", "new text"),)

def test_the_shipped_skills_all_load():
    from pathlib import Path

    registry = SkillRegistry(Path(__file__).resolve().parent.parent / "skills")
    assert registry.errors() == {}
    assert {s.name for s in registry.skills()} >= {"technical-explainer", "executive-summary", "precise-answer"}
    for skill in registry.skills():
        assert skill.description and skill.instructions
        assert skill.top_k and skill.output_format  # each one visibly changes retrieval and format