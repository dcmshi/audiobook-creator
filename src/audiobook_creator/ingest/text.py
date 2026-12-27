"""Plain-text and Markdown ingest, parsed natively so it needs neither Docling nor PyTorch."""

import re
from pathlib import Path

from audiobook_creator.models import Block, BlockType, Document, DocumentMeta

TEXT_SUFFIXES = (".txt", ".md", ".markdown")

_ATX_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*$")
_SETEXT_UNDERLINE = re.compile(r"^(=+|-+)[ \t]*$")
_FENCE = re.compile(r"^[ \t]*(```|~~~)")
_RULE = re.compile(r"^[ \t]*([-*_])([ \t]*\1){2,}[ \t]*$")
_LIST_ITEM = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+")

# A line standing alone that reads as a chapter opening in an unmarked text file. Anchored on
# an explicit keyword: guessing from "short line in capitals" turns every shouted sentence
# and table label into a chapter break.
# Spelled-out numbers only, not any word: "Part of the problem is cost." is a sentence.
_NUMBER_WORDS = (
    "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    "fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|"
    "first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth"
)
_PLAIN_HEADING = re.compile(
    r"^(?:(?:chapter|part|book|section)[ \t]+(?:\d+|[ivxlcdm]+|" + _NUMBER_WORDS + r")\b.{0,80}"
    r"|prologue|epilogue|introduction|preface|foreword|afterword|conclusion"
    r"|acknowledge?ments|references|bibliography|appendix(?:[ \t]+\w+)?.{0,80})$",
    re.IGNORECASE,
)

_INLINE: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"!\[[^\]]*\]\([^)]*\)"), ""),  # images
    (re.compile(r"\[([^\]]+)\]\([^)]*\)"), r"\1"),  # links keep their text
    (re.compile(r"`+([^`]*)`+"), r"\1"),
    (re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1"), r"\2"),
    (re.compile(r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])"), r"\1"),
    (re.compile(r"(?<![\w_])_(?=\S)([^_\n]+?)(?<=\S)_(?![\w_])"), r"\1"),
]


def _read(path: Path) -> str:
    raw = path.read_bytes()
    encodings = ["utf-8-sig"]
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        encodings.insert(0, "utf-16")  # Notepad's "Unicode" save
    for encoding in encodings:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    # Old Windows exports. cp1252 leaves a few bytes undefined, hence the replace.
    return raw.decode("cp1252", errors="replace")


def _strip_inline(text: str) -> str:
    for pattern, replacement in _INLINE:
        text = pattern.sub(replacement, text)
    return text.strip()


def ingest_text(path: Path) -> Document:
    markdown = path.suffix.lower() != ".txt"
    lines = _read(path).replace("\r\n", "\n").replace("\r", "\n").split("\n")

    blocks: list[Block] = []
    paragraph: list[str] = []

    def flush() -> None:
        if not paragraph:
            return
        # Hard-wrapped lines are one paragraph: joining them is what stops the narrator
        # pausing at every line end of an 80-column file.
        text = " ".join(paragraph)
        paragraph.clear()
        if markdown:
            text = _strip_inline(text)
        elif len(text) <= 100 and _PLAIN_HEADING.match(text):
            blocks.append(Block(type=BlockType.HEADING, text=text, level=1))
            return
        if text:
            blocks.append(Block(type=BlockType.PARAGRAPH, text=text))

    in_fence = False
    for raw in lines:
        line = raw.strip()
        if markdown:
            if _FENCE.match(raw):
                flush()
                in_fence = not in_fence
                continue
            if in_fence:
                continue  # code is not narratable; reading it aloud helps nobody
            heading = _ATX_HEADING.match(line)
            if heading:
                flush()
                title = _strip_inline(heading.group(2))
                if title:
                    blocks.append(
                        Block(type=BlockType.HEADING, text=title, level=len(heading.group(1)))
                    )
                continue
            if paragraph and _SETEXT_UNDERLINE.match(line):
                title = _strip_inline(" ".join(paragraph))
                paragraph.clear()
                if title:
                    level = 1 if line.startswith("=") else 2
                    blocks.append(Block(type=BlockType.HEADING, text=title, level=level))
                continue
            if _RULE.match(line):
                flush()
                continue
            if _LIST_ITEM.match(raw):
                flush()  # each item is its own sentence-sized paragraph
                line = _LIST_ITEM.sub("", raw).strip()
            elif line.startswith(">"):
                line = line.lstrip("> \t")
        if not line:
            flush()
            continue
        paragraph.append(line)
    flush()

    title = next(
        (b.text for b in blocks if b.type is BlockType.HEADING and b.level == 1 and markdown),
        None,
    )
    meta = DocumentMeta(title=title or path.stem.replace("_", " ").strip() or "Untitled")
    return Document(meta=meta, blocks=blocks)
