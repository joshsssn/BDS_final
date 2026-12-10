"""Inference with the fine-tuned headline classifier (shared contract, used by the agent and the Gradio app).

    from classifier.predict import classify
    classify(["Chelsea in talks to sign Benfica midfielder"])
    # [{"label": "rumour", "scores": {"rumour": 0.93, "confirmed": 0.03, ...}}]

Model resolution (:func:`load_classifier` without argument): env ``HEADLINE_MODEL`` if set, else the
Hugging Face Hub repo ``Joshssn/football-transfer-headline-classifier``, falling back to the local
``models/headline-classifier`` when the Hub is unreachable. Runs on CPU (GPU used when available).
"""

from __future__ import annotations

import os
import threading
from functools import lru_cache
from pathlib import Path

from classifier.data import HUB_REPO, LABELS, MODEL_DIR

MAX_LEN = 64


class HeadlineClassifier:
    """A loaded tokenizer + sequence-classification model, ready to label headlines."""

    def __init__(self, source: str, batch_size: int = 64) -> None:
        import torch  # pylint: disable=import-outside-toplevel
        from transformers import (  # pylint: disable=import-outside-toplevel
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        self.source = source
        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.model = AutoModelForSequenceClassification.from_pretrained(source).to(self.device).eval()
        id2label = {int(i): label for i, label in self.model.config.id2label.items()}
        self.labels = [id2label[i] for i in range(len(id2label))]
        if len(self.labels) != len(LABELS) or set(self.labels) != set(LABELS):
            raise ValueError(f"{source} has labels {self.labels} outside the contract {list(LABELS)}")
        self._lock = threading.Lock()

    def classify(self, texts: list[str]) -> list[dict]:
        """One ``{"label", "scores"}`` dict per text; scores are softmax probabilities over the 4 labels."""
        import torch  # pylint: disable=import-outside-toplevel

        results: list[dict] = []
        texts = [str(text or "").strip() for text in texts]
        with self._lock, torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                chunk = texts[start : start + self.batch_size]
                encoded = self.tokenizer(
                    chunk, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt"
                ).to(self.device)
                probs = torch.softmax(self.model(**encoded).logits.float(), dim=-1).cpu().tolist()
                for row in probs:
                    scores = {label: round(float(p), 4) for label, p in zip(self.labels, row)}
                    results.append({"label": max(scores, key=scores.__getitem__), "scores": scores})
        return results


def _candidates(model: str | None) -> list[str]:
    """Sources to try, in order."""
    if model:
        return [model]
    env = os.getenv("HEADLINE_MODEL")
    if env:
        return [env]
    return [HUB_REPO, str(MODEL_DIR)]


@lru_cache(maxsize=4)
def load_classifier(model: str | None = None) -> HeadlineClassifier:
    """Load (once) and return the classifier from ``model`` or the default sources (see module doc).

    Raises:
        OSError: no candidate source could be loaded.
    """
    errors: list[str] = []
    for source in _candidates(model):
        if Path(source).is_absolute() and not Path(source).exists():
            errors.append(f"{source}: not found")
            continue
        try:
            return HeadlineClassifier(source)
        except Exception as error:  # pylint: disable=broad-exception-caught  # hub offline, missing repo...
            errors.append(f"{source}: {type(error).__name__}: {str(error)[:200]}")
    raise OSError("could not load the headline classifier; tried " + "; ".join(errors))


def classify(texts: list[str]) -> list[dict]:
    """Label headlines with the default classifier: ``[{"label": str, "scores": {label: prob}}]``."""
    if not texts:
        return []
    return load_classifier().classify(list(texts))


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(classify(sys.argv[1:] or ["Chelsea in talks to sign Benfica midfielder"]), indent=2))
