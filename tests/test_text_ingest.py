from pathlib import Path

from audiobook_creator.ingest.stage import ingest
from audiobook_creator.ingest.text import ingest_text
from audiobook_creator.models import BlockType
from audiobook_creator.structure.chapters import split_chapters


def _blocks(doc):
    return [(b.type.value, b.level, b.text) for b in doc.blocks]


def test_txt_joins_hard_wrapped_lines_into_paragraphs(tmp_path: Path):
    path = tmp_path / "my_notes.txt"
    path.write_text("First line\nwraps here.\n\n\nSecond paragraph.\n", encoding="utf-8")
    doc = ingest_text(path)
    assert _blocks(doc) == [
        ("paragraph", None, "First line wraps here."),
        ("paragraph", None, "Second paragraph."),
    ]
    assert doc.meta.title == "my notes"


def test_txt_chapter_lines_become_chapters(tmp_path: Path):
    path = tmp_path / "book.txt"
    path.write_text(
        "CHAPTER I\n\nIt was dark.\n\nChapter 2: The Storm\n\nIt rained.\n", encoding="utf-8"
    )
    chapters = split_chapters(ingest_text(path))
    assert [c.title for c in chapters] == ["CHAPTER I", "Chapter 2: The Storm"]
    assert chapters[1].blocks[0].text == "It rained."


def test_txt_does_not_promote_ordinary_short_lines(tmp_path: Path):
    path = tmp_path / "a.txt"
    path.write_text("STOP!\n\nPart of the problem is cost.\n\n# not markdown\n", encoding="utf-8")
    assert all(b.type is BlockType.PARAGRAPH for b in ingest_text(path).blocks)


def test_txt_decodes_windows_encodings(tmp_path: Path):
    cp = tmp_path / "old.txt"
    cp.write_bytes("caf\xe9 \x93quoted\x94".encode("latin-1"))
    assert ingest_text(cp).blocks[0].text == "café “quoted”"
    utf16 = tmp_path / "notepad.txt"
    utf16.write_text("héllo", encoding="utf-16")
    assert ingest_text(utf16).blocks[0].text == "héllo"
    bom = tmp_path / "bom.txt"
    bom.write_text("hello", encoding="utf-8-sig")
    assert ingest_text(bom).blocks[0].text == "hello"


def test_markdown_structure_and_inline_markup(tmp_path: Path):
    path = tmp_path / "doc.md"
    path.write_text(
        "# The Title\n\n"
        "Some **bold** and *soft* text with a [link](http://x.test) and `code`.\n\n"
        "## Part A ##\n\n"
        "- first item\n- second item\n\n"
        "```python\nprint('never narrated')\n```\n\n"
        "Setext\n------\n\n"
        "> quoted line\n\n"
        "---\n\n"
        "![alt](img.png)\n\n"
        "snake_case_name stays, 2 * 3 * 4 stays.\n",
        encoding="utf-8",
    )
    doc = ingest_text(path)
    assert doc.meta.title == "The Title"
    assert _blocks(doc) == [
        ("heading", 1, "The Title"),
        ("paragraph", None, "Some bold and soft text with a link and code."),
        ("heading", 2, "Part A"),
        ("paragraph", None, "first item"),
        ("paragraph", None, "second item"),
        ("heading", 2, "Setext"),
        ("paragraph", None, "quoted line"),
        ("paragraph", None, "snake_case_name stays, 2 * 3 * 4 stays."),
    ]


def test_stage_routes_text_without_docling(tmp_path: Path, monkeypatch):
    from audiobook_creator.ingest import stage

    def boom(*a, **k):
        raise AssertionError("text must not go through docling")

    monkeypatch.setattr(stage, "ingest_with_docling", boom)
    path = tmp_path / "Notes.TXT"
    path.write_text("hello there", encoding="utf-8")
    assert ingest(str(path), tmp_path / "assets").blocks[0].text == "hello there"


def test_empty_file_yields_no_blocks(tmp_path: Path):
    path = tmp_path / "empty.txt"
    path.write_text("\n\n  \n", encoding="utf-8")
    assert ingest_text(path).blocks == []
