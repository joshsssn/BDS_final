"""Search the document index: hybrid dense (cosine) + BM25 retrieval.

    from rag.retrieve import search
    search("Can a player be registered with three clubs in one season?", k=5)

Each hit is `{"chunk_id", "doc_id", "title", "section", "text", "score", "source_url"}` plus `citation`
(`Doc:<chunk_id>`), `dense_score` (cosine, 0-1) and `bm25_score` (normalised to the best hit of the query).

Ranking: `score = DENSE_WEIGHT * cosine + (1 - DENSE_WEIGHT) * bm25 / max_bm25`. The dense part finds paraphrases
("three clubs in one season" -> "a maximum of three clubs during one season"); BM25 rescues exact terms the small
embedding model blurs (article numbers, "TPO", "Webster"). Relevance for refusals is judged on the cosine of the best
hit (`is_relevant`), which, unlike the fused score, does not depend on the other hits of the query.

Context expansion (`with_context`, used by the agent): a long article is split into parts of ~280 words, and a rule
often runs across the cut (a list of limits can end one part and its last item open the next).
The best hits therefore bring along the neighbouring parts of the same section, marked `context_of`.
"""

import json
import math
import os
import re
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rag import citation_id
from rag.index import QUERY_INSTRUCTIONS, load_encoder

DEFAULT_INDEX_DIR = "data/rag_index"
DENSE_WEIGHT = 0.75
# Below this cosine (bge-small-en-v1.5, query instruction on) the best passage is treated as off-topic:
# calibrated on the corpus, answerable rule questions score 0.75-0.84 and off-topic ones 0.40-0.60. Football questions
# the corpus does not answer can still score 0.70 (e.g. "Who won the 2018 World Cup?"): the writer and the
# verifier handle those, this threshold only stops the agent from citing passages about another subject.
DEFAULT_MIN_SCORE = 0.62
# Context expansion: neighbouring parts are added for the best `CONTEXT_HITS` hits, at most `CONTEXT_EXTRA` in all.
CONTEXT_HITS = 3
CONTEXT_EXTRA = 4
# ...and only for hits whose cosine is within this margin of the best one (a weak hit brings no context).
CONTEXT_MARGIN = 0.05
# Dense candidates re-ranked with BM25 (the whole index is small, this only bounds the work per query).
CANDIDATES = 50

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = set(
    "a an the of to in on for and or by with is are was were be been can could may might must shall should do does "
    "did at as from that this these those it its his her their there what which who whom how when where why if "
    "than then into about over under one any all no not".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case alphanumeric tokens without stop words."""
    return [token for token in _TOKEN.findall(text.lower()) if token not in _STOPWORDS]


class BM25:
    """Okapi BM25 over the chunk texts (k1 = 1.5, b = 0.75), small enough to build at load time."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.saturation, self.length_weight = k1, b
        self.freqs = [Counter(tokenize(document)) for document in documents]
        self.lengths = np.array([sum(freq.values()) for freq in self.freqs], dtype=np.float32)
        self.avg_length = float(self.lengths.mean()) if len(self.lengths) else 0.0
        df: Counter[str] = Counter(token for freq in self.freqs for token in freq)
        n = len(documents)
        self.idf = {token: math.log(1 + (n - count + 0.5) / (count + 0.5)) for token, count in df.items()}

    def scores(self, query: str, indices: list[int] | None = None) -> np.ndarray:
        """BM25 score of each document (or of `indices` only, in that order)."""
        terms = [term for term in set(tokenize(query)) if term in self.idf]
        rows = range(len(self.freqs)) if indices is None else indices
        out = np.zeros(len(rows), dtype=np.float32)
        for position, row in enumerate(rows):
            relative_length = self.lengths[row] / (self.avg_length or 1)
            norm = self.saturation * (1 - self.length_weight + self.length_weight * relative_length)
            freq = self.freqs[row]
            out[position] = sum(
                self.idf[term] * freq[term] * (self.saturation + 1) / (freq[term] + norm)
                for term in terms
                if term in freq
            )
        return out


@dataclass
class Retriever:
    """Index loaded in memory with its encoder."""

    chunks: list[dict[str, Any]]
    vectors: np.ndarray
    model: str
    encoder: Any = None
    bm25: BM25 | None = None

    @classmethod
    def load(cls, directory: str | Path = DEFAULT_INDEX_DIR, encoder=None) -> "Retriever":
        """Load `chunks.json`, `embeddings.npy` and `meta.json` from `directory`."""
        directory = Path(directory)
        if not (directory / "embeddings.npy").exists():
            raise FileNotFoundError(f"no document index in {directory}: run `python -m rag.index` first")
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        chunks = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        vectors = np.load(directory / "embeddings.npy").astype(np.float32)
        retriever = cls(chunks=chunks, vectors=vectors, model=meta["model"], encoder=encoder)
        retriever.bm25 = BM25([f"{chunk['title']} {chunk['section']} {chunk['text']}" for chunk in chunks])
        return retriever

    def embed_query(self, query: str) -> np.ndarray:
        """Normalised query vector (with the model's query instruction)."""
        if self.encoder is None:
            self.encoder = load_encoder(self.model)
        text = QUERY_INSTRUCTIONS.get(self.model, "") + query
        vector = np.asarray(self.encoder.encode([text], normalize_embeddings=True), dtype=np.float32)[0]
        return vector / max(float(np.linalg.norm(vector)), 1e-12)

    def search(  # pylint: disable=too-many-locals
        self, query: str, k: int = 5, min_score: float | None = None
    ) -> list[dict[str, Any]]:
        """The `k` best passages for `query`, best first; with `min_score`, only those whose cosine reaches it."""
        if not query.strip() or not self.chunks:
            return []
        dense = self.vectors @ self.embed_query(query)
        candidates = list(np.argsort(-dense)[: max(CANDIDATES, k)])
        # Exact-term hits the dense model missed (e.g. "Article 17") join the candidates too.
        lexical_all = self.bm25.scores(query) if self.bm25 else np.zeros(len(self.chunks), dtype=np.float32)
        candidates += [int(i) for i in np.argsort(-lexical_all)[:10] if int(i) not in candidates]
        lexical = lexical_all[candidates]
        top_lexical = float(lexical.max()) if len(lexical) else 0.0
        hits = []
        for position, row in enumerate(candidates):
            bm25 = float(lexical[position]) / top_lexical if top_lexical > 0 else 0.0
            cosine = float(dense[row])
            hits.append((DENSE_WEIGHT * cosine + (1 - DENSE_WEIGHT) * bm25, cosine, bm25, int(row)))
        hits.sort(key=lambda hit: hit[0], reverse=True)
        results = []
        for score, cosine, bm25, row in hits:
            if min_score is not None and cosine < min_score:
                continue
            chunk = self.chunks[row]
            results.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "title": chunk["title"],
                    "section": chunk["section"],
                    "text": chunk["text"],
                    "score": round(score, 4),
                    "source_url": chunk.get("source_url", ""),
                    "citation": citation_id(chunk["chunk_id"]),
                    "dense_score": round(cosine, 4),
                    "bm25_score": round(bm25, 4),
                }
            )
            if len(results) == k:
                break
        return results


    def with_context(  # pylint: disable=too-many-locals
        self, hits: list[dict[str, Any]], top: int = CONTEXT_HITS, extra: int = CONTEXT_EXTRA,
        margin: float = CONTEXT_MARGIN,
    ) -> list[dict[str, Any]]:
        """`hits` with the previous and next parts of the same section around each of the `top` best ones whose
        cosine is within `margin` of the best (at most `extra` parts added, none already present). An added part
        keeps its hit's scores (it is read as that hit's continuation, not ranked on its own) and carries
        `context_of` (the chunk id of that hit)."""
        rows = {chunk["chunk_id"]: row for row, chunk in enumerate(self.chunks)}
        present = {hit["chunk_id"] for hit in hits}
        best = max((float(hit.get("dense_score", hit.get("score", 0.0))) for hit in hits), default=0.0)
        out: list[dict[str, Any]] = []
        added = 0
        for rank, hit in enumerate(hits):
            row = rows.get(hit["chunk_id"])
            close = float(hit.get("dense_score", hit.get("score", 0.0))) >= best - margin
            before: list[dict[str, Any]] = []
            after: list[dict[str, Any]] = []
            if rank < top and row is not None and close:
                for neighbour, side in ((row - 1, before), (row + 1, after)):
                    if added >= extra or not 0 <= neighbour < len(self.chunks):
                        continue
                    chunk = self.chunks[neighbour]
                    same_section = chunk["doc_id"] == hit["doc_id"] and chunk["section"] == hit["section"]
                    if not same_section or chunk["chunk_id"] in present:
                        continue
                    present.add(chunk["chunk_id"])
                    added += 1
                    side.append({
                        **{key: hit[key] for key in ("score", "dense_score", "bm25_score") if key in hit},
                        "chunk_id": chunk["chunk_id"], "doc_id": chunk["doc_id"], "title": chunk["title"],
                        "section": chunk["section"], "text": chunk["text"],
                        "source_url": chunk.get("source_url", ""), "citation": citation_id(chunk["chunk_id"]),
                        "context_of": hit["chunk_id"],
                    })
            out += before + [hit] + after
        return out


_LOCK = threading.Lock()
_STATE: dict[str, Retriever | None] = {"retriever": None}


def default_index_dir() -> str:
    """Index directory, overridable with `RAG_INDEX_DIR`."""
    return os.getenv("RAG_INDEX_DIR", DEFAULT_INDEX_DIR)


def default_min_score() -> float:
    """Relevance threshold (cosine of the best hit), overridable with `RAG_MIN_SCORE`."""
    return float(os.getenv("RAG_MIN_SCORE", str(DEFAULT_MIN_SCORE)))


def get_retriever() -> Retriever:
    """Process-wide retriever, loaded on first use (thread-safe: the Gradio app serves requests in threads)."""
    with _LOCK:
        if _STATE["retriever"] is None:
            _STATE["retriever"] = Retriever.load(default_index_dir())
        return _STATE["retriever"]


def search(query: str, k: int = 5) -> list[dict[str, Any]]:
    """The `k` best passages for `query` (shared contract of the project), best first."""
    return get_retriever().search(query, k=k)


def is_relevant(hits: list[dict[str, Any]], threshold: float | None = None) -> bool:
    """True when the best hit is close enough to the question for the documents to be worth citing."""
    limit = default_min_score() if threshold is None else threshold
    return bool(hits) and max(hit.get("dense_score", hit["score"]) for hit in hits) >= limit
