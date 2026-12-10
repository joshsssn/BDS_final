"""Evaluate the fine-tuned classifier and the two baselines on the held-out test split (new BDS contribution).

Systems compared (same ``test.csv``, never used for training or model selection):

* ``finetuned``: the DistilBERT model fine-tuned by ``classifier.train`` (``models/headline-classifier``
  by default, or ``--model``);
* ``zeroshot``: ``results/classifier/predictions_zeroshot.csv`` written by ``classifier.baselines``;
* ``llm``: ``results/classifier/predictions_llm.csv`` written by ``classifier.baselines``.

A system whose predictions are missing is skipped (and reported as such).

Outputs in ``results/classifier/``:
``metrics.json`` (accuracy, macro-F1, per-class precision/recall/F1/support, confusion matrices),
``predictions.csv`` (``id, headline, gold, finetuned, zeroshot, llm``), ``confusion_<system>.png``,
``errors.csv`` (every misclassified test headline, per system) and ``README.md`` (summary tables and
error examples for the report).

Usage
-----
    python -m classifier.evaluate
    python -m classifier.evaluate --model Joshssn/football-transfer-headline-classifier
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from classifier.data import LABELS, MODEL_DIR, RESULTS_DIR, read_split, rel_to_root, write_csv

SYSTEMS = ("finetuned", "zeroshot", "llm")
SYSTEM_NAMES = {
    "finetuned": "Fine-tuned DistilBERT",
    "zeroshot": "Zero-shot NLI (DistilBERT-MNLI)",
    "llm": "Plain LLM prompt",
}


def compute_metrics(gold: list[str], pred: list[str]) -> dict[str, Any]:
    """Accuracy, macro-F1, per-class P/R/F1/support and the confusion matrix (rows = gold, cols = predicted)."""
    labels = list(LABELS)
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, pred, labels=labels, average=None, zero_division=0
    )
    return {
        "n": len(gold),
        "accuracy": round(float(accuracy_score(gold, pred)), 4),
        "macro_f1": round(float(f1_score(gold, pred, labels=labels, average="macro", zero_division=0)), 4),
        "per_class": {
            label: {
                "precision": round(float(precision[i]), 4),
                "recall": round(float(recall[i]), 4),
                "f1": round(float(f1[i]), 4),
                "support": int(support[i]),
            }
            for i, label in enumerate(labels)
        },
        "confusion_matrix": {"labels": labels, "matrix": confusion_matrix(gold, pred, labels=labels).tolist()},
    }


def _read_predictions(path: Path) -> dict[str, tuple[str, str]]:
    """``{id: (headline, pred)}`` from a ``predictions_<system>.csv`` file."""
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["id"]: (row.get("headline", ""), row["pred"]) for row in csv.DictReader(handle)}


def _norm(text: str) -> str:
    """Lower-cased alphanumeric form of a headline, used to detect train/test duplicates."""
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text.lower()).split())


def train_test_overlap(test_rows: list[dict[str, str]], data_dir: str | None = None) -> int | None:
    """Number of test headlines whose normalised text also appears in ``train.csv`` (None: no train split)."""
    try:
        train_texts = {_norm(row["headline"]) for row in read_split("train", data_dir)}
    except FileNotFoundError:
        return None
    return sum(_norm(row["headline"]) in train_texts for row in test_rows)


def plot_confusion(metrics: dict[str, Any], title: str, path: Path) -> None:
    """Save a confusion-matrix heatmap (counts, rows = gold) as PNG."""
    import matplotlib  # pylint: disable=import-outside-toplevel

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel

    matrix = metrics["confusion_matrix"]["matrix"]
    labels = metrics["confusion_matrix"]["labels"]
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=150)
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels=[label.replace("_", "\n") for label in labels], fontsize=8)
    ax.set_yticks(range(len(labels)), labels=[label.replace("_", "\n") for label in labels], fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    ax.set_title(f"{title}\nacc {metrics['accuracy']:.3f} · macro-F1 {metrics['macro_f1']:.3f}", fontsize=9)
    peak = max((max(row) for row in matrix), default=0) or 1
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha="center", va="center", fontsize=9,
                    color="white" if value > peak / 2 else "black")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _markdown(metrics: dict[str, Any], errors: list[dict[str, str]], notes: list[str], n_examples: int) -> str:
    """The summary README of the results folder."""
    systems = [s for s in SYSTEMS if s in metrics["systems"]]
    lines = [
        "# Headline classifier: test results",
        "",
        f"Held-out test split: {metrics['n_test']} headlines "
        f"({', '.join(f'{k}: {v}' for k, v in metrics['test_label_counts'].items())}). "
        "Never used for training or model selection.",
        "",
        "| System | Accuracy | Macro-F1 |",
        "|---|---:|---:|",
    ]
    lines += [
        f"| {SYSTEM_NAMES[s]} | {metrics['systems'][s]['accuracy']:.3f} | {metrics['systems'][s]['macro_f1']:.3f} |"
        for s in systems
    ]
    lines += ["", ("One split of this size is noisy (the fine-tuned macro-F1 varies by several points from one CV "
                   "fold to another, see the per-fold table): the main result is the 5-fold cross-validation in "
                   "[`cv_README.md`](cv_README.md) (`python -m classifier.cross_validate`).")]
    lines += ["", "## Per-class F1", "", "| Class | " + " | ".join(SYSTEM_NAMES[s] for s in systems) + " |",
              "|---|" + "---:|" * len(systems)]
    for label in LABELS:
        cells = [f"{metrics['systems'][s]['per_class'][label]['f1']:.3f}" for s in systems]
        support = metrics["test_label_counts"].get(label, 0)
        lines.append(f"| {label} (n={support}) | " + " | ".join(cells) + " |")
    lines += ["", "Confusion matrices: " + ", ".join(f"`confusion_{s}.png`" for s in systems) + "."]
    if notes:
        lines += ["", "## Notes", ""] + [f"- {note}" for note in notes]
    if "finetuned" in systems:
        ft_errors = [e for e in errors if e["system"] == "finetuned"]
        pairs = Counter((e["gold"], e["pred"]) for e in ft_errors).most_common(5)
        lines += ["", "## Error analysis (fine-tuned model)", "",
                  f"{len(ft_errors)} misclassified test headlines (all systems: `errors.csv`). "
                  "Most frequent confusions:",
                  ""]
        lines += [f"- gold `{g}` predicted `{p}`: {n}" for (g, p), n in pairs]
        lines += ["", "| Headline | Gold | Predicted |", "|---|---|---|"]
        lines += [f"| {e['headline'].replace('|', '/')} | {e['gold']} | {e['pred']} |" for e in ft_errors[:n_examples]]
    return "\n".join(lines) + "\n"


def evaluate(  # pylint: disable=too-many-locals
    model: str | None = None,
    data_dir: str | None = None,
    results_dir: str | Path = RESULTS_DIR,
    skip_finetuned: bool = False,
    n_examples: int = 25,
) -> dict[str, Any]:
    """Score every available system on ``test.csv`` and write the result files; returns ``metrics.json``."""
    results_dir = Path(results_dir)
    rows = read_split("test", data_dir)
    gold = [row["label"] for row in rows]
    preds: dict[str, list[str]] = {}
    notes: list[str] = []

    if not skip_finetuned:
        from classifier.predict import load_classifier  # pylint: disable=import-outside-toplevel

        source = model or str(MODEL_DIR)
        classifier = load_classifier(source)
        preds["finetuned"] = [r["label"] for r in classifier.classify([row["headline"] for row in rows])]
        notes.append(f"Fine-tuned model loaded from `{rel_to_root(source) if Path(source).exists() else source}`.")
    for system in ("zeroshot", "llm"):
        path = results_dir / f"predictions_{system}.csv"
        if not path.exists():
            notes.append(f"`{system}` skipped: run `python -m classifier.baselines --system {system}` first.")
            continue
        by_id = _read_predictions(path)
        missing = [row["id"] for row in rows if row["id"] not in by_id]
        if missing:
            notes.append(f"`{system}` skipped: its predictions miss {len(missing)} test ids (stale file?).")
            continue
        changed = [row["id"] for row in rows if by_id[row["id"]][0] and by_id[row["id"]][0] != row["headline"]]
        if changed:
            notes.append(f"`{system}` skipped: {len(changed)} test ids now carry another headline (stale file?).")
            continue
        preds[system] = [by_id[row["id"]][1] for row in rows]
        info_path = results_dir / f"predictions_{system}.json"
        if info_path.exists():
            info = json.loads(info_path.read_text(encoding="utf-8"))
            if system == "llm":
                notes.append(f"LLM baseline: model `{info.get('model')}`, {info.get('fallbacks', 0)} headline(s) "
                             f"without a valid answer counted as `not_transfer`.")
            else:
                notes.append(f"Zero-shot baseline: model `{info.get('model')}`, one hypothesis per class.")

    overlap = train_test_overlap(rows, data_dir)
    if overlap:
        notes.append(f"Leakage warning: {overlap} test headline(s) also appear (normalised) in train.csv.")
    metrics: dict[str, Any] = {
        "split": "test",
        "train_test_overlap": overlap,
        "n_test": len(rows),
        "test_label_counts": {label: gold.count(label) for label in LABELS},
        "systems": {system: compute_metrics(gold, pred) for system, pred in preds.items()},
        "notes": notes,
    }
    train_log = results_dir / "train_log.json"
    if train_log.exists():
        log = json.loads(train_log.read_text(encoding="utf-8"))
        metrics["finetuned_training"] = {k: log.get(k) for k in ("best_epoch", "best_val", "n_train", "n_val")}

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    table = [
        {"id": row["id"], "headline": row["headline"], "gold": row["label"],
         **{system: preds[system][i] if system in preds else "" for system in SYSTEMS}}
        for i, row in enumerate(rows)
    ]
    write_csv(results_dir / "predictions.csv", table, ["id", "headline", "gold", *SYSTEMS])
    errors = [
        {"system": system, "id": row["id"], "headline": row["headline"], "gold": row["gold"], "pred": row[system]}
        for system in preds
        for row in table
        if row[system] != row["gold"]
    ]
    write_csv(results_dir / "errors.csv", errors, ["system", "id", "headline", "gold", "pred"])
    for system, system_metrics in metrics["systems"].items():
        plot_confusion(system_metrics, SYSTEM_NAMES[system], results_dir / f"confusion_{system}.png")
    (results_dir / "README.md").write_text(_markdown(metrics, errors, notes, n_examples), encoding="utf-8")

    for system, m in metrics["systems"].items():
        print(f"{SYSTEM_NAMES[system]:<34} acc={m['accuracy']:.3f} macro-F1={m['macro_f1']:.3f}", flush=True)
    return metrics


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Evaluate the 3 headline classifiers on test.csv.")
    parser.add_argument("--model", default=None, help="fine-tuned model path or Hub id (default models/...)")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--skip-finetuned", action="store_true")
    parser.add_argument("--examples", type=int, default=25, help="misclassified examples listed in README.md")
    args = parser.parse_args(argv)
    evaluate(args.model, args.data_dir, args.results_dir, args.skip_finetuned, args.examples)


if __name__ == "__main__":
    main()
