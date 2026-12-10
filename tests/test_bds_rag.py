"""BDS project: chunking, indexing and retrieval of the document RAG (`rag/`).

The unit tests use a tiny corpus and a deterministic hashing encoder (no model download, no network). The last test
checks the real index of `data/rag_index` with the real model, and is skipped when either is not available offline.
"""

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from rag import citation_id
from rag import chunking
from rag.chunking import Document, chunk_document, heading_of, load_documents, split_sections, word_count
from rag.index import build_index
from rag.retrieve import BM25, Retriever, is_relevant, tokenize

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_KEYS = {"chunk_id", "doc_id", "title", "section", "text", "score", "source_url"}


class HashingEncoder:
    """Bag-of-words hashed into 256 dimensions: similar texts get similar vectors, deterministically."""

    model_name = "test-hashing-encoder"

    def __init__(self):
        self.calls = 0

    def encode(self, texts, normalize_embeddings=True, **_):
        """One normalised vector per text."""
        self.calls += len(texts)
        out = np.zeros((len(texts), 256), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                out[row, int(hashlib.md5(token.encode()).hexdigest(), 16) % 256] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-12) if normalize_embeddings else out


REGULATION = """Title: Test Regulations on Transfers
Source: https://example.org/regs.pdf
License: test

TABLE OF CONTENTS
Article 1 Scope 4
Article 2 Registration of players across many
clubs 5
Article 1 Scope
1. These regulations apply to every club.
Article 2 Registration of players across many clubs
1. A player may only be registered with one club at a time.
2. Players may be registered with a maximum of three clubs during one season. During this period, a player
is only eligible to play official matches for two clubs.
Article 2bis Bridge transfer
No club may take part in a bridge transfer of a player.
Annexe 3 Article 1 Objectives
The transfer matching system ensures transparency.
"""

WIKI = """Title: Loan (sports) (Wikipedia)
Source: https://en.wikipedia.org/wiki/Loan_(sports)
License: CC BY-SA 4.0

A loan is an arrangement in which a player plays temporarily for a club other than the one he is contracted to.

== Association football ==

{body}

=== England ===

In England, clubs may loan players to other clubs during the transfer window.

== References ==

Smith, J. (2020). Loans. Football Journal.
"""


def write_corpus(directory: Path, body_words: int = 700) -> Path:
    """Two documents and a manifest in `directory`."""
    directory.mkdir(parents=True, exist_ok=True)
    body = " ".join(f"Loan sentence number {i} about temporary moves." for i in range(body_words // 6))
    (directory / "test_regs.txt").write_text(REGULATION, encoding="utf-8")
    (directory / "wiki_loan.txt").write_text(WIKI.format(body=body), encoding="utf-8")
    (directory / "manifest.csv").write_text(
        "doc_id,title,source_url,license,kind,retrieved\n"
        + "test_regs,Test Regulations,https://example.org/regs.pdf,test,regulation,2026-12-10\n"
        + "wiki_loan,Loan (sports) (Wikipedia),https://en.wikipedia.org/wiki/Loan_(sports),CC BY-SA,wikipedia,"
        + "2026-12-10\n",
        encoding="utf-8",
    )
    return directory


# ---------- chunking ----------


def test_headings_are_recognised_and_toc_lines_are_not():
    assert heading_of("Article 5 Registration")[1] == "article-5"
    assert heading_of("Article 5bis Bridge transfer")[1] == "article-5bis"
    assert heading_of("Article 100Compliance audits")[1] == "article-100"
    assert heading_of("Annexe 3 Article 5 TMS user requirements")[1] == "annex-3-article-5"
    assert heading_of("Annex A Exceptions policy")[1] == "annex-a"
    assert heading_of("=== Origins ===")[2] == 3
    assert heading_of("Article 1 Scope 9") is None  # table of contents
    assert heading_of("Article 17 paragraph 2 applies.") is None  # a reference inside the text
    assert heading_of("Annex A.") is None


def test_regulation_sections_follow_articles_and_skip_the_table_of_contents(tmp_path):
    documents = load_documents(write_corpus(tmp_path / "docs"))
    regs = next(document for document in documents if document.doc_id == "test_regs")
    assert regs.title == "Test Regulations" and regs.kind == "regulation"
    sections = split_sections(regs)
    slugs = [section.slug for section in sections]
    assert slugs == ["preamble", "article-1", "article-2", "article-2bis", "annex-3-article-1"]
    assert not any("Scope 4" in paragraph for paragraph in sections[0].paragraphs)  # table-of-contents line
    article_2 = sections[2]
    assert article_2.title == "Article 2 Registration of players across many clubs"
    # hard-wrapped lines are joined into one paragraph per numbered item
    assert article_2.paragraphs[1].startswith("2. Players may be registered with a maximum of three clubs")
    assert "official matches for two clubs" in article_2.paragraphs[1]


def test_wiki_sections_keep_their_path_and_drop_references(tmp_path):
    documents = load_documents(write_corpus(tmp_path / "docs"))
    wiki = next(document for document in documents if document.doc_id == "wiki_loan")
    chunks = list(chunk_document(wiki))
    sections = {chunk.section for chunk in chunks}
    assert sections == {"Introduction", "Association football", "Association football > England"}
    assert all("Football Journal" not in chunk.text for chunk in chunks)
    england = next(chunk for chunk in chunks if chunk.section.endswith("England"))
    assert england.chunk_id == "wiki_loan#association-football-england"
    assert england.source_url == "https://en.wikipedia.org/wiki/Loan_(sports)"


def test_long_sections_are_split_with_overlap_and_bounded_size(tmp_path):
    documents = load_documents(write_corpus(tmp_path / "docs", body_words=1500))
    wiki = next(document for document in documents if document.doc_id == "wiki_loan")
    parts = [chunk for chunk in chunk_document(wiki) if chunk.section == "Association football"]
    assert len(parts) >= 4
    assert [part.chunk_id for part in parts[:3]] == [
        "wiki_loan#association-football", "wiki_loan#association-football-part2", "wiki_loan#association-football-part3"
    ]
    for part in parts:
        assert word_count(part.text) <= chunking.MAX_WORDS + chunking.OVERLAP_WORDS + 80
    for previous, current in zip(parts, parts[1:]):
        tail = " ".join(previous.text.split()[-chunking.OVERLAP_WORDS:])
        assert current.text.startswith(f"... {tail}")
    assert all(word_count(part.text) >= chunking.MIN_WORDS for part in parts[:-1])


def test_tiny_chunks_are_dropped():
    document = Document("d", "D", "", "wikipedia", "== Squad ==\nAs of 2026\n== History ==\n" + "word " * 50)
    assert [chunk.section for chunk in chunk_document(document)] == ["History"]


# ---------- index ----------


def test_index_is_built_and_idempotent(tmp_path):
    docs = write_corpus(tmp_path / "docs")
    out = tmp_path / "index"
    encoder = HashingEncoder()
    meta = build_index(docs, out, encoder=encoder)
    assert meta["rebuilt"] and meta["n_documents"] == 2 and meta["model"] == "test-hashing-encoder"
    vectors = np.load(out / "embeddings.npy")
    chunks = json.loads((out / "chunks.json").read_text(encoding="utf-8"))
    assert vectors.shape == (meta["n_chunks"], 256) and len(chunks) == meta["n_chunks"]
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    assert {"chunk_id", "doc_id", "title", "section", "text", "source_url"} <= set(chunks[0])

    first_calls = encoder.calls
    assert build_index(docs, out, encoder=encoder)["rebuilt"] is False  # unchanged corpus: nothing to do
    assert encoder.calls == first_calls

    # one document changes: only its new chunk is embedded again
    regs = docs / "test_regs.txt"
    added = "Article 3 Loans\nA loan lasts at least one registration period and at most one year.\n"
    regs.write_text(regs.read_text(encoding="utf-8") + added,
                    encoding="utf-8")
    meta = build_index(docs, out, encoder=encoder)
    assert meta["rebuilt"] and meta["embedded_now"] == 1 and encoder.calls == first_calls + 1


def test_crlf_checkout_does_not_rebuild_the_index(tmp_path):
    docs = write_corpus(tmp_path / "docs")
    out = tmp_path / "index"
    encoder = HashingEncoder()
    build_index(docs, out, encoder=encoder)
    for path in docs.iterdir():  # what `git checkout` with core.autocrlf does on Windows
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert build_index(docs, out, encoder=encoder)["rebuilt"] is False


def test_empty_corpus_is_an_error(tmp_path):
    (tmp_path / "docs").mkdir()
    with pytest.raises(ValueError, match="no chunk"):
        build_index(tmp_path / "docs", tmp_path / "index", encoder=HashingEncoder())


# ---------- retrieval ----------


@pytest.fixture(name="retriever")
def fixture_retriever(tmp_path):
    """Retriever over the test corpus with the hashing encoder."""
    build_index(write_corpus(tmp_path / "docs"), tmp_path / "index", encoder=HashingEncoder())
    return Retriever.load(tmp_path / "index", encoder=HashingEncoder())


def test_search_returns_the_contract_with_citations(retriever):
    hits = retriever.search("maximum of three clubs during one season registered", k=3)
    assert len(hits) == 3 and CONTRACT_KEYS <= set(hits[0])
    assert hits[0]["chunk_id"] == "test_regs#article-2"
    assert hits[0]["citation"] == citation_id("test_regs#article-2") == "Doc:test_regs#article-2"
    assert re.fullmatch(r"Doc:[a-z0-9_]+#[a-z0-9-]+", hits[0]["citation"])
    assert [hit["score"] for hit in hits] == sorted((hit["score"] for hit in hits), reverse=True)
    assert retriever.search("   ") == []


def test_bm25_rescues_exact_terms(retriever):
    hits = retriever.search("bridge", k=1)
    assert hits[0]["section"] == "Article 2bis Bridge transfer" and hits[0]["bm25_score"] == 1.0
    scores = BM25(["bridge transfer rules", "loan rules"]).scores("bridge")
    assert scores[0] > 0 and scores[1] == 0


def test_relevance_threshold(retriever):
    hits = retriever.search("maximum of three clubs during one season", k=2)
    assert is_relevant(hits, threshold=0.2)
    assert not is_relevant(retriever.search("sourdough bread baking recipe", k=2), threshold=0.2)
    assert not is_relevant([], threshold=0.0)
    assert retriever.search("sourdough bread baking recipe", k=2, min_score=0.2) == []


def test_missing_index_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="rag.index"):
        Retriever.load(tmp_path / "nowhere")


# ---------- the real index (optional) ----------


def test_real_index_answers_the_proposal_question():
    index = ROOT / "data" / "rag_index"
    if not (index / "embeddings.npy").exists():
        pytest.skip("no real index: run `python -m rag.index`")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        retriever = Retriever.load(index)
        hits = retriever.search("Can a player be registered with three clubs in one season?", k=5)
    except Exception as error:  # pylint: disable=broad-exception-caught
        pytest.skip(f"embedding model not available offline: {error}")
    assert hits[0]["chunk_id"].startswith("fifa_rstp_2025#article-5")
    assert "maximum of three clubs" in hits[0]["text"] and is_relevant(hits)
    assert not is_relevant(retriever.search("How do I bake sourdough bread?", k=3))


def test_best_hits_bring_the_next_and_previous_parts_of_their_section():
    chunks = [
        {"chunk_id": f"regs#article-{n}{suffix}", "doc_id": "regs", "title": "Regs", "section": f"Article {n}",
         "text": f"text {n}{suffix}", "source_url": ""}
        for n, suffix in [(1, ""), (2, ""), (2, "-part2"), (2, "-part3"), (3, "")]
    ]
    retriever = Retriever(chunks=chunks, vectors=np.zeros((5, 4), dtype=np.float32), model="none")
    hit = {**chunks[2], "citation": "Doc:regs#article-2-part2", "score": 0.9, "dense_score": 0.8}
    weak = {**chunks[4], "citation": "Doc:regs#article-3", "score": 0.5, "dense_score": 0.5}
    out = retriever.with_context([hit, weak])
    assert [row["chunk_id"] for row in out] == [
        "regs#article-2", "regs#article-2-part2", "regs#article-2-part3", "regs#article-3"
    ]  # same section only, nothing around the weak hit, previous part before the hit
    assert out[0]["context_of"] == out[2]["context_of"] == "regs#article-2-part2"
    assert out[0]["dense_score"] == 0.8 and "context_of" not in out[1]
