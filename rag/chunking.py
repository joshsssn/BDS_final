"""Heading-aware chunking of the document corpus.

A corpus file (`data/docs/<doc_id>.txt`) starts with `Title:`, `Source:` and `License:` lines, then the text with
its headings kept as lines:

- regulations: `Article 5 Registration`, `Annexe 3 Article 5 TMS user requirements`, `Annexe 1 Release of ...`;
- Wikipedia: `== History ==`, `=== Origins ===` (MediaWiki levels).

A chunk never crosses a heading, so that every passage can be cited as `Doc:<doc_id>#<section>` and a claim about
"Article 5" is checked against the text of Article 5. Long sections are split into chunks of about
`TARGET_WORDS` words (never more than `MAX_WORDS`) with `OVERLAP_WORDS` words of overlap.
"""

import csv
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator

TARGET_WORDS = 280
MAX_WORDS = 350
MIN_WORDS = 200
OVERLAP_WORDS = 40
# A trailing piece shorter than this is merged into the previous chunk of its section.
MERGE_BELOW_WORDS = 80
# Shorter chunks ("As of 1 September 2026" above a squad table) carry nothing worth citing.
MIN_CHUNK_WORDS = 8

# Wikipedia sections that hold no prose worth retrieving.
SKIPPED_SECTIONS = {
    "references", "external links", "see also", "notes", "further reading", "bibliography", "citations",
    "sources", "footnotes", "explanatory notes", "notes and references",
}

_WIKI_HEADING = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$")
# "Article 5 Registration", "Article 5bis Bridge transfer", "Annexe 3 Article 5 TMS user requirements".
# The title must start with a capital letter (or be empty) and must not end with a page number (table of contents).
_ARTICLE_HEADING = re.compile(r"^(?:Annexe\s+(\d+)\s+)?Article\s+(\d+[a-z]*)(?:\s*([A-Z\"'‘“(].{0,110}))?$")
# FIFA numbers its annexes ("Annexe 3 International transfer ..."), UEFA letters them ("Annex A Exceptions policy").
_ANNEXE_HEADING = re.compile(r"^Annexe?\s+(\d+|[A-Z])\s+([A-Z][a-z].{1,110})$")
_TOC_LINE = re.compile(r"\s\d{1,3}$")
# A hard-wrapped regulation line that starts a new paragraph: "1. ...", "a) ...", "i) ...".
_ITEM_START = re.compile(r"^(?:\d{1,2}(?:\.\d+)*\.\s|[a-z]{1,4}\)\s|[-•]\s)")
_SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+")


@dataclass
class Document:
    """One corpus file with its manifest metadata."""

    doc_id: str
    title: str
    source_url: str
    kind: str
    text: str


@dataclass
class Section:
    """A run of paragraphs under one heading."""

    title: str  # shown to the user, e.g. "Article 5 Registration" or "History > Origins"
    slug: str  # used in the citation id, e.g. "article-5"
    paragraphs: list[str]


@dataclass
class Chunk:
    """One retrievable passage."""

    chunk_id: str  # "<doc_id>#<slug>" or "<doc_id>#<slug>-part<n>"
    doc_id: str
    title: str
    section: str
    text: str
    source_url: str
    kind: str

    def embedding_text(self) -> str:
        """Text given to the embedding model: the document and section names give the passage its context."""
        return f"{self.title} | {self.section}\n{self.text}"

    def to_dict(self) -> dict[str, str]:
        """JSON-serialisable form stored in the index."""
        return asdict(self)


def slugify(text: str) -> str:
    """`Article 5bis Bridge transfer` -> `article-5bis-bridge-transfer`."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def word_count(text: str) -> int:
    """Number of whitespace-separated words."""
    return len(text.split())


def read_manifest(docs_dir: Path) -> dict[str, dict[str, str]]:
    """Rows of `manifest.csv` by doc_id (empty when the manifest is missing)."""
    path = docs_dir / "manifest.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["doc_id"].strip(): row for row in csv.DictReader(handle) if row.get("doc_id")}


def load_documents(docs_dir: Path | str) -> list[Document]:
    """Every `*.txt` of `docs_dir`, with title and URL from the manifest (or the file header), sorted by id."""
    docs_dir = Path(docs_dir)
    manifest = read_manifest(docs_dir)
    documents = []
    for path in sorted(docs_dir.glob("*.txt")):
        raw = path.read_text(encoding="utf-8", errors="replace")
        header, body = split_header(raw)
        row = manifest.get(path.stem, {})
        documents.append(
            Document(
                doc_id=path.stem,
                title=(row.get("title") or header.get("title") or path.stem).strip(),
                source_url=(row.get("source_url") or header.get("source") or "").strip(),
                kind=(row.get("kind") or ("wikipedia" if path.stem.startswith("wiki_") else "regulation")).strip(),
                text=body,
            )
        )
    return documents


def split_header(raw: str) -> tuple[dict[str, str], str]:
    """Split the `Key: value` header lines (Title, Source, License) from the body."""
    lines = raw.splitlines()
    header: dict[str, str] = {}
    index = 0
    while index < len(lines):
        match = re.match(r"^(Title|Source|License):\s*(.*)$", lines[index])
        if not match:
            break
        header[match.group(1).lower()] = match.group(2)
        index += 1
    return header, "\n".join(lines[index:])


def heading_of(line: str) -> tuple[str, str, int] | None:
    """(display title, slug, level) when `line` is a heading, else None. Regulation headings have level 1."""
    stripped = line.strip()
    wiki = _WIKI_HEADING.match(stripped)
    if wiki:
        return wiki.group(2).strip(), slugify(wiki.group(2)), len(wiki.group(1))
    if _TOC_LINE.search(stripped):
        return None
    article = _ARTICLE_HEADING.match(stripped)
    if article:
        annexe, number, _ = article.groups()
        slug = f"annex-{annexe}-article-{number}" if annexe else f"article-{number}"
        return stripped, slug.lower(), 1
    annexe = _ANNEXE_HEADING.match(stripped)
    if annexe and not stripped.split()[2:3] == ["Article"]:
        return stripped, f"annex-{annexe.group(1).lower()}", 1
    return None


def split_sections(document: Document) -> list[Section]:  # pylint: disable=too-many-locals
    """Cut a document at its headings. Text before the first heading is the introduction (or preamble)."""
    is_regulation = document.kind == "regulation"
    first = Section("Preamble" if is_regulation else "Introduction", "preamble" if is_regulation else "intro", [])
    sections = [first]
    path: list[tuple[int, str]] = []  # Wikipedia heading stack: (level, title)
    used: dict[str, int] = {}
    buffer: list[str] = []

    def flush() -> None:
        sections[-1].paragraphs.extend(join_paragraphs(buffer, hard_wrapped=is_regulation))
        buffer.clear()

    lines = document.text.splitlines()
    headings = [heading_of(line) for line in lines]
    # A regulation heading met twice is a table-of-contents entry wrapped over two lines (so its page number was
    # not on the same line) the first time: only the last occurrence opens the article.
    last_line = {heading[1]: index for index, heading in enumerate(headings) if heading and heading[2] == 1}
    for index, (line, heading) in enumerate(zip(lines, headings)):
        if heading is not None and heading[2] == 1 and last_line[heading[1]] != index:
            heading = None
        if heading is None:
            if sections[-1] is first and is_regulation and _TOC_LINE.search(line.strip()) and word_count(line) <= 14:
                continue  # table of contents of the preamble
            buffer.append(line)
            continue
        flush()
        title, slug, level = heading
        if line.lstrip().startswith("="):
            path = [(lvl, name) for lvl, name in path if lvl < level] + [(level, title)]
            title = " > ".join(name for _, name in path)
            slug = slugify(title)
        used[slug] = used.get(slug, 0) + 1
        if used[slug] > 1:
            slug = f"{slug}-{used[slug]}"
        sections.append(Section(title, slug, []))
    flush()
    return [
        section for section in sections
        if section.paragraphs and section.title.split(" > ")[-1].strip().lower() not in SKIPPED_SECTIONS
    ]


def join_paragraphs(lines: list[str], hard_wrapped: bool) -> list[str]:
    """Paragraphs of a block of lines. Regulation PDFs are hard-wrapped: their lines are joined until a blank
    line or a numbered item; Wikipedia text has one paragraph per line."""
    paragraphs: list[str] = []
    current: list[str] = []
    for line in lines:
        text = line.strip()
        if not text:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue
        if not hard_wrapped or _ITEM_START.match(text):
            if current:
                paragraphs.append(" ".join(current))
            current = [text]
            if not hard_wrapped:
                paragraphs.append(" ".join(current))
                current = []
            continue
        current.append(text)
    if current:
        paragraphs.append(" ".join(current))
    return [re.sub(r"\s+", " ", paragraph) for paragraph in paragraphs if paragraph.strip()]


def split_long(paragraph: str, max_words: int = MAX_WORDS) -> list[str]:
    """Split a paragraph longer than `max_words` at sentence ends (or, failing that, every `max_words` words)."""
    if word_count(paragraph) <= max_words:
        return [paragraph]
    pieces: list[str] = []
    current: list[str] = []
    for sentence in _SENTENCE_END.split(paragraph):
        words = sentence.split()
        while len(words) > max_words:  # a "sentence" longer than a chunk (lists, tables)
            if current:
                pieces.append(" ".join(current))
                current = []
            pieces.append(" ".join(words[:max_words]))
            words = words[max_words:]
        if current and len(current) + len(words) > TARGET_WORDS:
            pieces.append(" ".join(current))
            current = []
        current.extend(words)
    if current:
        pieces.append(" ".join(current))
    return pieces


def pack(paragraphs: list[str]) -> list[str]:
    """Group paragraphs into chunks of about `TARGET_WORDS` words; each chunk after the first starts with the
    last `OVERLAP_WORDS` words of the previous one."""
    units = [piece for paragraph in paragraphs for piece in split_long(paragraph)]
    groups: list[list[str]] = []
    current: list[str] = []
    size = 0
    for unit in units:
        words = word_count(unit)
        if current and (size + words > MAX_WORDS or size >= TARGET_WORDS):
            groups.append(current)
            current, size = [], 0
        current.append(unit)
        size += words
    if current:
        if groups and size < MERGE_BELOW_WORDS and sum(map(word_count, groups[-1])) + size <= MAX_WORDS + 70:
            groups[-1].extend(current)
        else:
            groups.append(current)

    chunks: list[str] = []
    for index, group in enumerate(groups):
        text = "\n".join(group)
        if index:
            tail = " ".join(chunks[-1].split()[-OVERLAP_WORDS:]) if OVERLAP_WORDS else ""
            text = f"... {tail}\n{text}" if tail else text
        chunks.append(text)
    return chunks


def chunk_document(document: Document) -> Iterator[Chunk]:
    """Chunks of one document, in reading order."""
    for section in split_sections(document):
        for index, text in enumerate(pack(section.paragraphs)):
            if word_count(text) < MIN_CHUNK_WORDS:
                continue
            suffix = f"-part{index + 1}" if index else ""
            yield Chunk(
                chunk_id=f"{document.doc_id}#{section.slug}{suffix}",
                doc_id=document.doc_id,
                title=document.title,
                section=section.title,
                text=text,
                source_url=document.source_url,
                kind=document.kind,
            )


def chunk_corpus(documents: Iterable[Document]) -> list[Chunk]:
    """Chunks of every document."""
    return [chunk for document in documents for chunk in chunk_document(document)]
