"""Document RAG over the regulation and Wikipedia corpus of `data/docs/` (new contribution of the BDS project).

- `rag.chunking`: heading-aware chunking (regulation articles, Wikipedia sections), ~200-350 words per chunk.
- `rag.index`: `build_index(docs_dir, out_dir)` embeds the chunks and stores numpy vectors + JSON metadata.
- `rag.retrieve`: `search(query, k)` returns the best passages (dense cosine + BM25 hybrid) with their citation id.

Citation ids have the form `Doc:<doc_id>#<section-slug>[-<n>]`, for example `Doc:fifa_rstp_2025#article-5`.
"""

CITATION_PREFIX = "Doc:"


def citation_id(chunk_id: str) -> str:
    """Citation id of a chunk: `fifa_rstp_2025#article-5` -> `Doc:fifa_rstp_2025#article-5`."""
    return f"{CITATION_PREFIX}{chunk_id}"
