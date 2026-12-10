"""Model card and Hugging Face Hub upload for the fine-tuned headline classifier.

The card is generated from ``results/classifier/train_log.json`` and, when it exists,
``results/classifier/metrics.json`` (so push after ``classifier.evaluate`` to publish the test metrics).
The token comes from ``HF_TOKEN`` or the ``huggingface-cli login`` cache.

Usage
-----
    python -m classifier.hub                    # write the card and push models/headline-classifier
    python -m classifier.hub --card-only        # only (re)write models/headline-classifier/README.md
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from classifier.data import BASE_MODEL, HUB_REPO, LABEL_DEFINITIONS, LABELS, MODEL_DIR, RESULTS_DIR


def _load_json(path: Path) -> dict[str, Any] | None:
    """JSON content of ``path``, or None when it does not exist."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def model_card(results_dir: str | Path = RESULTS_DIR, repo_id: str = HUB_REPO) -> str:
    """Markdown model card (YAML metadata + data, labels, training, metrics, limitations)."""
    results_dir = Path(results_dir)
    log = _load_json(results_dir / "train_log.json") or {}
    metrics = _load_json(results_dir / "metrics.json") or {}
    config = log.get("config", {})
    systems = metrics.get("systems", {})
    finetuned = systems.get("finetuned", {})

    meta = [
        "---",
        "language: en",
        "license: apache-2.0",
        f"base_model: {config.get('base_model', BASE_MODEL)}",
        "pipeline_tag: text-classification",
        "tags: [football, transfers, news, distilbert, text-classification]",
    ]
    if finetuned:
        meta += [
            "model-index:",
            f"- name: {repo_id.split('/')[-1]}",
            "  results:",
            "  - task: {type: text-classification}",
            "    dataset: {name: football transfer headlines (held-out test split), type: custom}",
            "    metrics:",
            f"    - {{type: accuracy, value: {finetuned['accuracy']}}}",
            f"    - {{type: f1, name: macro-F1, value: {finetuned['macro_f1']}}}",
        ]
    meta.append("---")

    body = [
        f"# {repo_id.split('/')[-1]}",
        "",
        (
            "DistilBERT fine-tuned to tag English football transfer-news headlines, built for the *Football Scout "
            "Assistant* (Business Data Science course project). It filters a news feed before rumour extraction."
        ),
        "",
        "## Labels",
        "",
        *[f"- `{label}`: {LABEL_DEFINITIONS[label]}" for label in LABELS],
        "",
        "## Usage",
        "",
        "```python",
        "from transformers import pipeline",
        f'clf = pipeline("text-classification", model="{repo_id}", top_k=None)',
        'clf("Chelsea in talks to sign Benfica midfielder")',
        "```",
        "",
        "## Data",
        "",
        (
            "Headlines (title, URL and source only, never the article text) from public RSS feeds (BBC, Guardian, "
            "Sky Sports, Daily Mail and other outlets) in December 2026, plus Internet Archive snapshots of the BBC, "
            "Sky Sports and Daily Mail feeds during the 2023-2025 transfer windows (to find more rare-class "
            "examples). Labels: two LLM annotators, disagreements settled by an LLM adjudicator, then 304 labels "
            "checked by a human. Some publishers reserve text-and-data mining rights: course project, "
            "non-commercial use only. Held-out test split of 20 %; 10 % of train is held out as a validation set "
            "for early stopping. The test split is never used for training or model selection."
        ),
    ]
    if log:
        counts = log.get("train_label_counts", {})
        body += [
            "",
            f"Train: {log.get('n_train')} headlines, validation: {log.get('n_val')} "
            f"(class counts before the validation carve-out: {', '.join(f'{k} {v}' for k, v in counts.items())}).",
            "",
            "## Training",
            "",
            f"`{config.get('base_model', BASE_MODEL)}`, max length {config.get('max_len')}, batch "
            f"{config.get('batch_size')}, AdamW lr {config.get('lr')} (weight decay {config.get('weight_decay')}), "
            f"linear schedule with {config.get('warmup_ratio')} warm-up, up to {config.get('epochs')} epochs with "
            f"early stopping (patience {config.get('patience')}) on validation macro-F1, "
            f"{'inverse-frequency class-weighted' if config.get('class_weights') else 'plain'} cross-entropy, "
            f"{'fp16' if config.get('fp16') and log.get('device') == 'cuda' else 'fp32'} on "
            f"{log.get('gpu') or log.get('device')}, seed {config.get('seed')}. "
            f"Selected epoch: {log.get('best_epoch')}; training time {log.get('train_seconds')} s.",
        ]
    if systems:
        names = {"finetuned": "This model", "zeroshot": "Zero-shot NLI (typeform/distilbert-base-uncased-mnli)",
                 "llm": "Plain LLM prompt"}
        body += [
            "",
            "## Results on the held-out test split",
            "",
            f"{metrics.get('n_test')} headlines.",
            "",
            "| System | Accuracy | Macro-F1 |",
            "|---|---:|---:|",
            *[f"| {names.get(s, s)} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} |" for s, m in systems.items()],
        ]
        if finetuned:
            body += ["", "| Class | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
            body += [
                f"| {label} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['support']} |"
                for label, v in finetuned["per_class"].items()
            ]
    body += [
        "",
        "## Limitations",
        "",
        "- Headline only: the article body may contradict it (clickbait, question headlines, live blogs).",
        "- English, 2025-2026 news; club and player names drift, so accuracy will decay over time.",
        (
            "- Small dataset (under 2,000 headlines, few `denied_collapsed`) labelled mostly by LLMs: borderline "
            "cases between `rumour` "
            "and `confirmed` (\"set to\", \"agree terms\", \"medical\") are ambiguous even for humans."
        ),
        "- Not a fact checker: `confirmed` means the headline *reports* a done deal, not that it happened.",
    ]
    return "\n".join(meta + body) + "\n"


def push_to_hub(
    model_dir: str | Path = MODEL_DIR,
    results_dir: str | Path = RESULTS_DIR,
    repo_id: str | None = None,
    private: bool = False,
) -> str:
    """Write the model card into ``model_dir`` and upload the folder to ``repo_id``; returns the repo URL."""
    from huggingface_hub import HfApi  # pylint: disable=import-outside-toplevel

    repo_id = repo_id or HUB_REPO
    model_dir = Path(model_dir)
    (model_dir / "README.md").write_text(model_card(results_dir, repo_id), encoding="utf-8")
    api = HfApi(token=os.getenv("HF_TOKEN") or None)
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload fine-tuned headline classifier",
        allow_patterns=["*.json", "*.safetensors", "*.txt", "README.md"],
    )
    url = f"https://huggingface.co/{repo_id}"
    print(f"pushed {model_dir} to {url}", flush=True)
    return url


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Write the model card and push the classifier to the Hub.")
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--repo", default=HUB_REPO)
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--card-only", action="store_true")
    args = parser.parse_args(argv)
    if args.card_only:
        path = Path(args.model_dir) / "README.md"
        path.write_text(model_card(args.results_dir, args.repo), encoding="utf-8")
        print(f"wrote {path}")
        return
    push_to_hub(args.model_dir, args.results_dir, args.repo, args.private)


if __name__ == "__main__":
    main()
