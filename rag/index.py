"""Build the embedding index of the document corpus.

    python -m rag.index                      # data/docs -> data/rag_index
    python -m rag.index --docs-dir D --out-dir O --force

Output (no external vector database: 1.5k chunks fit in memory and a dot product is enough):

- `chunks.json`: the chunks (chunk_id, doc_id, title, section, text, source_url, kind), in index order;
- `embeddings.npy`: float32 matrix (n_chunks x dim), L2-normalised, so cosine similarity is a dot product;
- `meta.json`: model name, dimension, chunking parameters and a fingerprint of the corpus.

Embedding model: `BAAI/bge-small-en-v1.5` (33M parameters, 384 dimensions). It is as light as all-MiniLM-L6-v2 and
runs on CPU (a Hugging Face Space has no GPU), but it scores about 10 points higher on the MTEB retrieval
benchmark, and it was trained for asymmetric search (short question -> long passage) with a query instruction.

Indexing is idempotent: when the corpus, the chunking parameters and the model are unchanged, nothing is rebuilt;
when some documents change, only chunks whose text is new are embedded again (vectors are reused by text hash).
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from rag import chunking
from rag.chunking import Chunk, chunk_corpus, load_documents

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
# bge models expect this prefix on queries (not on passages).
QUERY_INSTRUCTIONS = {"BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: "}
INDEX_VERSION = 1


def model_name() -> str:
    """Embedding model, overridable with `RAG_EMBEDDING_MODEL`."""
    return os.getenv("RAG_EMBEDDING_MODEL", DEFAULT_MODEL)


def load_encoder(name: str | None = None):
    """The sentence-transformers model (CPU unless `RAG_DEVICE` says otherwise)."""
    from sentence_transformers import SentenceTransformer  # pylint: disable=import-outside-toplevel

    return SentenceTransformer(name or model_name(), device=os.getenv("RAG_DEVICE", "cpu"))


def chunking_params() -> dict[str, int]:
    """Chunking parameters, part of the fingerprint: changing one rebuilds the index."""
    return {
        "target_words": chunking.TARGET_WORDS,
        "max_words": chunking.MAX_WORDS,
        "overlap_words": chunking.OVERLAP_WORDS,
        "min_chunk_words": chunking.MIN_CHUNK_WORDS,
        "version": INDEX_VERSION,
    }


def corpus_fingerprint(docs_dir: Path, model: str) -> str:
    """Hash of every corpus file, the chunking code and parameters, and the model.

    Line endings are normalised first: a Git checkout with `core.autocrlf` (Windows) must not look like a change.
    """
    digest = hashlib.sha256()
    digest.update(json.dumps({"model": model, **chunking_params()}, sort_keys=True).encode())
    digest.update(_normalised_bytes(Path(chunking.__file__)))
    for path in sorted([*docs_dir.glob("*.txt"), *docs_dir.glob("manifest.csv")]):
        digest.update(path.name.encode())
        digest.update(_normalised_bytes(path))
    return digest.hexdigest()


def _normalised_bytes(path: Path) -> bytes:
    """File content with `\\r\\n` line endings turned into `\\n`."""
    return path.read_bytes().replace(b"\r\n", b"\n")


def text_hash(text: str) -> str:
    """Key of the vector cache."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def read_existing(out_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray | None]:
    """Metadata, chunks and vectors of a previous build (empty when there is none or it is unreadable)."""
    try:
        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        chunks = json.loads((out_dir / "chunks.json").read_text(encoding="utf-8"))
        vectors = np.load(out_dir / "embeddings.npy")
    except (OSError, ValueError):
        return {}, [], None
    if len(chunks) != len(vectors):
        return {}, [], None
    return meta, chunks, vectors


def build_index(  # pylint: disable=too-many-locals
    docs_dir: str | Path = "data/docs",
    out_dir: str | Path = "data/rag_index",
    force: bool = False,
    encoder=None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Chunk and embed the corpus of `docs_dir` into `out_dir`; returns the metadata of the index.

    `encoder` (anything with `encode(texts, normalize_embeddings=True)`) is injectable for tests.
    """
    docs_dir, out_dir = Path(docs_dir), Path(out_dir)
    name = getattr(encoder, "model_name", None) or model_name()
    fingerprint = corpus_fingerprint(docs_dir, name)
    meta, old_chunks, old_vectors = read_existing(out_dir)
    if not force and meta.get("fingerprint") == fingerprint:
        return {**meta, "rebuilt": False}

    chunks: list[Chunk] = chunk_corpus(load_documents(docs_dir))
    if not chunks:
        raise ValueError(f"no chunk to index in {docs_dir}: add .txt documents first")
    texts = [chunk.embedding_text() for chunk in chunks]

    cache: dict[str, np.ndarray] = {}
    if old_vectors is not None and meta.get("model") == name:
        cache = {row.get("text_hash", ""): vector for row, vector in zip(old_chunks, old_vectors)}
    missing = [i for i, text in enumerate(texts) if text_hash(text) not in cache]
    started = time.perf_counter()
    if missing:
        encoder = encoder or load_encoder(name)
        fresh = np.asarray(
            encoder.encode([texts[i] for i in missing], batch_size=batch_size, normalize_embeddings=True,
                           show_progress_bar=False),
            dtype=np.float32,
        )
        for i, vector in zip(missing, fresh):
            cache[text_hash(texts[i])] = vector
    vectors = np.stack([cache[text_hash(text)] for text in texts]).astype(np.float32)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [{**chunk.to_dict(), "text_hash": text_hash(text)} for chunk, text in zip(chunks, texts)]
    np.save(out_dir / "embeddings.npy", vectors)
    (out_dir / "chunks.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    meta = {
        "model": name,
        "dimension": int(vectors.shape[1]),
        "n_chunks": len(rows),
        "n_documents": len({row["doc_id"] for row in rows}),
        "fingerprint": fingerprint,
        "chunking": chunking_params(),
        "embedded_now": len(missing),
        "embedding_seconds": round(time.perf_counter() - started, 2),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {**meta, "rebuilt": True}


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--docs-dir", default="data/docs")
    parser.add_argument("--out-dir", default="data/rag_index")
    parser.add_argument("--force", action="store_true", help="rebuild even if the corpus is unchanged")
    args = parser.parse_args()
    meta = build_index(args.docs_dir, args.out_dir, force=args.force)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
