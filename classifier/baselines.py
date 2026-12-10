"""The two baselines the fine-tuned classifier is compared with (new BDS contribution).

(a) ``zeroshot``: the base-model family without any training on our headlines. A DistilBERT model
    fine-tuned on MNLI (``typeform/distilbert-base-uncased-mnli``) scores one hypothesis per class
    ("This headline is about ...") through the Hugging Face zero-shot pipeline; the most entailed
    hypothesis gives the label.
(b) ``llm``: a plain prompt to the generative LLM of the project (``app.llm.client``, OpenRouter in our
    setup). The prompt gives the 4 class definitions and 25 numbered headlines per call, and asks for a
    JSON object mapping each number to a label. Answers are cached in ``results/classifier/llm_cache.json``
    (key: model + prompt version + headline), so a rerun costs nothing; failed batches are retried, then
    split in halves; a headline that still has no valid label falls back to ``not_transfer`` and is
    counted in the ``fallbacks`` field of the output.

Both write ``results/classifier/predictions_<system>.csv`` (``id, headline, pred``), read by
``classifier.evaluate``.

Usage
-----
    python -m classifier.baselines --system zeroshot          # test split, free, runs locally
    python -m classifier.baselines --system llm               # test split, paid (cached afterwards)
    python -m classifier.baselines --system llm --size large  # use LLM_MODEL_LARGE instead
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from classifier.data import LABEL_DEFINITIONS, LABELS, RESULTS_DIR, read_split, write_csv

ZEROSHOT_MODEL = "typeform/distilbert-base-uncased-mnli"
# Hypotheses fed to the NLI model, one per class (the pipeline uses them verbatim: template "{}").
HYPOTHESES: dict[str, str] = {
    "rumour": "This headline is about a possible transfer that is rumoured, in talks or not yet done.",
    "confirmed": "This headline is about a transfer or signing that is completed and confirmed.",
    "denied_collapsed": "This headline is about a transfer that collapsed, was rejected or was denied.",
    "not_transfer": "This headline is not about a player transfer.",
}

PROMPT_VERSION = "v1"
LLM_BATCH = 25
LLM_CACHE = RESULTS_DIR / "llm_cache.json"
FALLBACK_LABEL = "not_transfer"

SYSTEM_PROMPT = (
    "You classify English football transfer-news headlines into exactly one of 4 classes:\n"
    + "\n".join(f"- {label}: {definition}" for label, definition in LABEL_DEFINITIONS.items())
    + "\nJudge from the headline text only. If a headline mixes signals, pick the status of the main move it "
    "reports. Reply with ONE JSON object only, no prose and no code fence, mapping each headline number "
    'to its class, e.g. {"1": "rumour", "2": "not_transfer"}.'
)


# --------------------------------------------------------------------------- #
# (a) Zero-shot NLI
# --------------------------------------------------------------------------- #
def zeroshot_classify(texts: list[str], model: str = ZEROSHOT_MODEL, batch_size: int = 32) -> list[str]:
    """Label ``texts`` with an NLI model and one hypothesis per class (no training on our data)."""
    import torch  # pylint: disable=import-outside-toplevel
    from transformers import pipeline  # pylint: disable=import-outside-toplevel

    device = 0 if torch.cuda.is_available() else -1
    classifier = pipeline("zero-shot-classification", model=model, device=device)
    by_hypothesis = {hypothesis: label for label, hypothesis in HYPOTHESES.items()}
    outputs = classifier(
        texts,
        candidate_labels=list(HYPOTHESES.values()),
        hypothesis_template="{}",
        multi_label=False,
        batch_size=batch_size,
    )
    if isinstance(outputs, dict):
        outputs = [outputs]
    return [by_hypothesis[output["labels"][0]] for output in outputs]


# --------------------------------------------------------------------------- #
# (b) Plain LLM prompt
# --------------------------------------------------------------------------- #
def _cache_key(model_name: str, headline: str) -> str:
    """Stable cache key: the same headline with the same model and prompt is never paid twice."""
    return hashlib.sha1(f"{model_name}|{PROMPT_VERSION}|{headline}".encode("utf-8")).hexdigest()


def _load_cache(path: Path) -> dict[str, str]:
    """Cached labels (an empty dict when the cache does not exist yet)."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _model_name(model: Any) -> str:
    """Name of a LangChain chat model, used in the cache key."""
    return str(getattr(model, "model_name", None) or getattr(model, "model", None) or type(model).__name__)


def build_user_prompt(headlines: list[str]) -> str:
    """Numbered headlines (1-based) for one LLM call."""
    return "Headlines:\n" + "\n".join(f"{i}. {headline}" for i, headline in enumerate(headlines, 1))


def parse_llm_labels(content: str, n: int) -> dict[int, str]:
    """Valid ``{index (0-based): label}`` pairs found in one reply; unknown labels and indices are dropped."""
    from app.llm.client import parse_json_object  # pylint: disable=import-outside-toplevel

    data = parse_json_object(content)
    if isinstance(data, dict) and isinstance(data.get("labels"), (dict, list)):
        data = data["labels"]
    if isinstance(data, list):
        data = {str(i): value for i, value in enumerate(data, 1)}
    labels: dict[int, str] = {}
    for key, value in data.items():
        label = str(value).strip().lower().replace(" ", "_").replace("/", "_")
        label = {"denied": "denied_collapsed", "collapsed": "denied_collapsed", "rumor": "rumour"}.get(label, label)
        try:
            index = int(str(key).strip().rstrip("."))
        except ValueError:
            continue
        if 1 <= index <= n and label in LABELS:
            labels[index - 1] = label
    return labels


def _ask(model: Any, headlines: list[str], retries: int) -> dict[int, str]:
    """One batched call with retries (exponential back-off); returns the labels it could parse."""
    from langchain_core.messages import HumanMessage, SystemMessage  # pylint: disable=import-outside-toplevel

    best: dict[int, str] = {}
    for attempt in range(retries + 1):
        try:
            reply = model.invoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(build_user_prompt(headlines))])
            content = reply.content if isinstance(reply.content, str) else str(reply.content)
            labels = parse_llm_labels(content, len(headlines))
            if len(labels) > len(best):
                best = labels
            if len(best) == len(headlines):
                return best
        except Exception as error:  # pylint: disable=broad-exception-caught  # network, JSON, provider errors
            print(f"LLM batch failed (attempt {attempt + 1}): {type(error).__name__}: {str(error)[:200]}", flush=True)
        if attempt < retries:
            time.sleep(2**attempt)
    return best


def _label_batch(model: Any, headlines: list[str], retries: int) -> list[str | None]:
    """Labels for one batch; missing ones are asked again in two halves (with one retry less), else ``None``."""
    labels = _ask(model, headlines, retries)
    missing = [i for i in range(len(headlines)) if i not in labels]
    if missing and retries > 0:
        half = (len(missing) + 1) // 2
        for chunk in (missing[:half], missing[half:]):
            if chunk:
                sub = _label_batch(model, [headlines[i] for i in chunk], retries - 1)
                labels.update({i: label for i, label in zip(chunk, sub) if label})
    return [labels.get(i) for i in range(len(headlines))]


def llm_classify(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    texts: list[str],
    model: Any = None,
    size: str = "small",
    batch_size: int = LLM_BATCH,
    cache_path: Path | str = LLM_CACHE,
    retries: int = 2,
    workers: int = 4,
) -> tuple[list[str], dict[str, int]]:
    """Label ``texts`` with a plain LLM prompt, ``batch_size`` headlines per call, through the cache.

    Args:
        model: a LangChain chat model; default ``app.llm.client.get_chat_model(size)``.
    Returns:
        The labels, and stats ``{"cached", "requested", "calls_batches", "fallbacks"}``.
    """
    if model is None:
        from app.llm.client import get_chat_model  # pylint: disable=import-outside-toplevel

        model = get_chat_model(size)  # type: ignore[arg-type]
    cache_path = Path(cache_path)
    cache = _load_cache(cache_path)
    name = _model_name(model)
    keys = [_cache_key(name, text) for text in texts]
    todo = sorted({text for text, key in zip(texts, keys) if key not in cache}, key=texts.index)
    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    stats = {"cached": len(texts) - sum(key not in cache for key in keys), "requested": len(todo)}
    stats["calls_batches"] = len(batches)

    def run(batch: list[str]) -> list[tuple[str, str | None]]:
        return list(zip(batch, _label_batch(model, batch, retries)))

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for results in pool.map(run, batches):
            for text, label in results:
                if label:
                    cache[_cache_key(name, text)] = label
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, indent=0, sort_keys=True), encoding="utf-8")

    labels = [cache.get(key) for key in keys]
    stats["fallbacks"] = sum(label is None for label in labels)
    stats["model"] = name  # type: ignore[assignment]
    return [label or FALLBACK_LABEL for label in labels], stats


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def run_baseline(
    system: str, split: str = "test", data_dir: str | None = None, results_dir: Path | str = RESULTS_DIR, **kwargs
) -> Path:
    """Predict ``split`` with one baseline and write ``predictions_<system>.csv``; returns its path."""
    rows = read_split(split, data_dir)
    texts = [row["headline"] for row in rows]
    started = time.perf_counter()
    info: dict[str, Any] = {"system": system, "split": split, "n": len(rows)}
    if system == "zeroshot":
        preds = zeroshot_classify(texts, **kwargs)
        info["model"] = kwargs.get("model", ZEROSHOT_MODEL)
    elif system == "llm":
        kwargs.setdefault("cache_path", Path(results_dir) / "llm_cache.json")
        preds, stats = llm_classify(texts, **kwargs)
        info.update(stats)
    else:
        raise ValueError(f"unknown system {system!r}: expected zeroshot or llm")
    info["seconds"] = round(time.perf_counter() - started, 1)
    path = Path(results_dir) / f"predictions_{system}.csv"
    write_csv(
        path,
        [{"id": row["id"], "headline": row["headline"], "pred": pred} for row, pred in zip(rows, preds)],
        ["id", "headline", "pred"],
    )
    (Path(results_dir) / f"predictions_{system}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{system}: wrote {path} ({info})", flush=True)
    return path


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Run the zero-shot and/or LLM baselines on a split.")
    parser.add_argument("--system", choices=["zeroshot", "llm", "both"], default="zeroshot")
    parser.add_argument("--split", default="test")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--size", choices=["small", "large"], default=os.getenv("CLASSIFIER_LLM_SIZE", "small"))
    parser.add_argument("--batch-size", type=int, default=LLM_BATCH)
    args = parser.parse_args(argv)
    systems = ["zeroshot", "llm"] if args.system == "both" else [args.system]
    for system in systems:
        extra = {"size": args.size, "batch_size": args.batch_size} if system == "llm" else {}
        run_baseline(system, args.split, args.data_dir, args.results_dir, **extra)


if __name__ == "__main__":
    main()
