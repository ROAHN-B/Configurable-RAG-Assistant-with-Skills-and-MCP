import pytest

from app.parsing import parse_document

MD = """# Leave Policy

Employees get 20 days of leave.

## Sick Leave

| Type | Days |
|------|------|
| Sick | 10 |

### Medical certificate

Needed after 3 days.

## Casual Leave

Eight days per year.
"""


def test_markdown_headings_tables_and_order(tmp_path):
    f = tmp_path / "policy.md"
    f.write_text(MD, encoding="utf-8")
    blocks = parse_document(f)

    assert [b.kind for b in blocks] == ["text", "table", "text", "text"]
    assert blocks[0].heading == "Leave Policy"
    assert blocks[1].heading == "Leave Policy > Sick Leave"
    assert "| Sick" in blocks[1].text and "Days" in blocks[1].text  # header kept with row
    assert blocks[2].heading == "Leave Policy > Sick Leave > Medical certificate"
    assert blocks[3].heading == "Leave Policy > Casual Leave"  # deeper heading was popped
    assert all(b.page is None for b in blocks)


def test_txt_splits_on_blank_lines(tmp_path):
    f = tmp_path / "notes.txt"
    f.write_text("First para.\n\n\nSecond para.\n", encoding="utf-8")
    assert [b.text for b in parse_document(f)] == ["First para.", "Second para."]


def test_unsupported_type_has_clear_error(tmp_path):
    f = tmp_path / "data.xyz"
    f.write_text("x")
    with pytest.raises(ValueError, match="Unsupported file type"):
        parse_document(f)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_document(tmp_path / "nope.md")