"""Build-time warm-up: download the models into the image cache so that the first visitor does not wait for them.

Run in the Dockerfile with `python -m space.warmup`. Every step is best-effort: a failure is printed and the build
goes on, since the app loads the models lazily anyway (only slower on the first request).

1. The RAG index: built from `data/docs` if `data/rag_index` is missing, then one search to cache the embedding
   model (`BAAI/bge-small-en-v1.5` unless `RAG_EMBEDDING_MODEL` says otherwise).
2. The fine-tuned headline classifier (`HEADLINE_MODEL` or the Hub repo), with one prediction.
"""

import sys
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def step(name: str, action: Callable[[], object]) -> bool:
    """Run one warm-up step, print its outcome and duration, never raise."""
    start = time.perf_counter()
    try:
        result = action()
    except Exception as error:  # pylint: disable=broad-exception-caught  # best-effort by design
        print(f"[warmup] {name}: FAILED ({type(error).__name__}: {error})", flush=True)
        return False
    print(f"[warmup] {name}: ok in {time.perf_counter() - start:.1f} s ({str(result)[:120]})", flush=True)
    return True


def rag_index() -> object:
    """Build the index if it is missing, then search once (loads and caches the embedding model)."""
    from rag.index import build_index  # pylint: disable=import-outside-toplevel
    from rag.retrieve import search  # pylint: disable=import-outside-toplevel

    if not (ROOT / "data" / "rag_index" / "meta.json").is_file():
        build_index(ROOT / "data" / "docs", ROOT / "data" / "rag_index")
    return [hit["chunk_id"] for hit in search("How many clubs can a player be registered with in one season?", k=2)]


def headline_classifier() -> object:
    """Load the classifier (downloads it from the Hub) and classify one headline."""
    from classifier.predict import classify, load_classifier  # pylint: disable=import-outside-toplevel

    load_classifier()
    return classify(["Chelsea in talks to sign Benfica midfielder"])[0]["label"]


def main() -> int:
    """Run every step; always exit 0 (warm-up failures must not break the image build)."""
    step("rag index + embedding model", rag_index)
    step("headline classifier", headline_classifier)
    return 0


if __name__ == "__main__":
    sys.exit(main())
