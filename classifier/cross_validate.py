"""Stratified k-fold cross-validation of the 3 headline classifiers (new BDS contribution).

Why
---
A single 80/20 split of ~1,800 headlines is noisy: the fine-tuned macro-F1 of one split depends on which
headlines fall into it (see the per-fold table of ``results/classifier/cv_README.md``). This script scores every system on every headline of ``labelled.csv`` exactly once as held-out data
and reports the mean and the sample standard deviation over the folds.

Protocol
--------
* ``StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`` over ``data/headlines/labelled.csv``.
* ``finetuned``: for each fold, :func:`classifier.train.train` is called unchanged (same
  :class:`~classifier.train.TrainConfig` defaults: 6 epochs max, patience 2, lr 5e-5, ...) on the 4 other
  folds; its validation set for early stopping is carved from those 4 folds only (``train_val_split``).
  The fold model is written under ``models/cv/fold_<k>/``, predicts the held-out fold, then is deleted.
* ``zeroshot``: :func:`classifier.baselines.zeroshot_classify` on every headline once (no training, so the
  folds only partition its predictions).
* ``llm``: :func:`classifier.baselines.llm_classify` on every headline once, through the same cache
  (``results/classifier/llm_cache.json``): already-labelled headlines cost nothing.

Outputs (the single-split files of ``classifier.evaluate`` are not touched)
-------
``results/classifier/cv_metrics.json`` (per-fold metrics, mean/std, pooled confusion matrices),
``results/classifier/cv_predictions.csv`` (out-of-fold predictions) and ``results/classifier/cv_README.md``.

Usage
-----
    python -m classifier.cross_validate
    python -m classifier.cross_validate --skip-llm      # offline
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import time
from pathlib import Path
from typing import Any, Callable

from classifier.data import LABELS, ROOT, RESULTS_DIR, SEED, read_split, write_csv
from classifier.evaluate import SYSTEM_NAMES, SYSTEMS, compute_metrics

CV_DIR = ROOT / "models" / "cv"
N_FOLDS = 5


def make_folds(rows: list[dict[str, str]], n_folds: int = N_FOLDS, seed: int = SEED) -> list[int]:
    """Fold index (0-based) of every row, stratified on the label."""
    from sklearn.model_selection import StratifiedKFold  # pylint: disable=import-outside-toplevel

    labels = [row["label"] for row in rows]
    fold_of = [0] * len(rows)
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, test_idx) in enumerate(splitter.split(labels, labels)):
        for i in test_idx:
            fold_of[i] = k
    return fold_of


def finetune_fold(
    train_rows: list[dict[str, str]], test_texts: list[str], fold_dir: Path, **config_overrides: Any
) -> tuple[list[str], dict[str, Any]]:
    """Train with ``classifier.train`` on ``train_rows`` (temp dir), predict ``test_texts``, delete the model."""
    # pylint: disable=import-outside-toplevel
    from classifier.predict import load_classifier
    from classifier.train import TrainConfig, train

    if fold_dir.exists():
        shutil.rmtree(fold_dir)
    data_dir = fold_dir / "data"
    write_csv(data_dir / "train.csv", train_rows, list(train_rows[0].keys()))
    config = TrainConfig(
        data_dir=str(data_dir), output_dir=str(fold_dir / "model"), results_dir=str(fold_dir), **config_overrides
    )
    try:
        log = train(config)
        classifier = load_classifier(str(fold_dir / "model"))
        preds = [r["label"] for r in classifier.classify(test_texts)]
        del classifier
    finally:
        shutil.rmtree(fold_dir, ignore_errors=True)
    summary = {k: log.get(k) for k in ("n_train", "n_val", "best_epoch", "train_seconds")}
    summary["epochs_run"] = len(log.get("history", []))
    return preds, summary


def _mean_std(values: list[float]) -> dict[str, float]:
    """Mean and sample standard deviation (ddof = 1), rounded."""
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": round(statistics.fmean(values), 4), "std": round(std, 4)}


def summarise(per_fold: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean/std over folds of accuracy, macro-F1 and per-class F1 for one system."""
    return {
        "accuracy": _mean_std([m["accuracy"] for m in per_fold]),
        "macro_f1": _mean_std([m["macro_f1"] for m in per_fold]),
        "per_class_f1": {label: _mean_std([m["per_class"][label]["f1"] for m in per_fold]) for label in LABELS},
    }


def _markdown(result: dict[str, Any]) -> str:
    """Short summary table for ``cv_README.md``."""
    systems = [s for s in SYSTEMS if s in result["systems"]]
    k = result["n_folds"]

    def cell(stat: dict[str, float]) -> str:
        return f"{stat['mean']:.3f} ± {stat['std']:.3f}"

    lines = [
        f"# Headline classifier: {k}-fold cross-validation",
        "",
        f"Stratified {k}-fold CV (seed {result['seed']}) over all {result['n']} labelled headlines "
        f"({', '.join(f'{lab}: {c}' for lab, c in result['label_counts'].items())}). Each headline is held out "
        "exactly once. Values: mean ± sample std over the folds. The fine-tuned model is retrained on each "
        "fold with the unchanged `classifier.train` procedure (early-stopping split carved from the training "
        "folds only); the zero-shot and LLM baselines need no training.",
        "",
        "| System | Accuracy | Macro-F1 | " + " | ".join(f"F1 {lab}" for lab in LABELS) + " |",
        "|---|---:|---:|" + "---:|" * len(LABELS),
    ]
    for s in systems:
        summ = result["systems"][s]["summary"]
        lines.append(
            f"| {SYSTEM_NAMES[s]} | {cell(summ['accuracy'])} | {cell(summ['macro_f1'])} | "
            + " | ".join(cell(summ["per_class_f1"][lab]) for lab in LABELS)
            + " |"
        )
    lines += ["", "Per-fold macro-F1:", "", "| System | " + " | ".join(f"fold {i + 1}" for i in range(k)) + " |",
              "|---|" + "---:|" * k]
    for s in systems:
        lines.append(f"| {SYSTEM_NAMES[s]} | "
                     + " | ".join(f"{m['macro_f1']:.3f}" for m in result["systems"][s]["folds"]) + " |")
    lines += ["", "Pooled confusion matrices (rows = gold, columns = predicted, order "
              + ", ".join(LABELS) + ") are in `cv_metrics.json`; out-of-fold predictions in `cv_predictions.csv`.",
              "The single held-out split (`README.md`, `metrics.json`) is kept for the demo and the model card.",
              "", f"Runtime: {result['seconds']:.0f} s. " + "; ".join(result["notes"])]
    return "\n".join(lines) + "\n"


def cross_validate(  # pylint: disable=too-many-arguments,too-many-locals
    data_dir: str | None = None,
    results_dir: str | Path = RESULTS_DIR,
    n_folds: int = N_FOLDS,
    seed: int = SEED,
    systems: tuple[str, ...] = SYSTEMS,
    cv_dir: str | Path = CV_DIR,
    zeroshot_fn: Callable[[list[str]], list[str]] | None = None,
    llm_fn: Callable[[list[str]], tuple[list[str], dict[str, Any]]] | None = None,
    **train_overrides: Any,
) -> dict[str, Any]:
    """Run the CV, write ``cv_metrics.json``, ``cv_predictions.csv`` and ``cv_README.md``; return the metrics."""
    started = time.perf_counter()
    results_dir, cv_dir = Path(results_dir), Path(cv_dir)
    rows = read_split("labelled", data_dir)
    texts = [row["headline"] for row in rows]
    gold = [row["label"] for row in rows]
    fold_of = make_folds(rows, n_folds, seed)
    preds: dict[str, list[str]] = {}
    notes: list[str] = []
    extra: dict[str, Any] = {}

    if "zeroshot" in systems:
        if zeroshot_fn is None:
            from classifier.baselines import zeroshot_classify  # pylint: disable=import-outside-toplevel

            zeroshot_fn = zeroshot_classify
        preds["zeroshot"] = zeroshot_fn(texts)
    if "llm" in systems:
        if llm_fn is None:
            from classifier.baselines import llm_classify  # pylint: disable=import-outside-toplevel

            llm_fn = llm_classify
        preds["llm"], stats = llm_fn(texts)
        extra["llm_stats"] = stats
        notes.append(f"LLM: {stats.get('requested', 0)} headline(s) newly requested in "
                     f"{stats.get('calls_batches', 0)} batch(es), {stats.get('fallbacks', 0)} fallback(s) "
                     "counted as `not_transfer`")
    if "finetuned" in systems:
        ft = [""] * len(rows)
        extra["finetuned_folds"] = []
        for k in range(n_folds):
            test_idx = [i for i, f in enumerate(fold_of) if f == k]
            train_rows = [row for row, f in zip(rows, fold_of) if f != k]
            print(f"--- fold {k + 1}/{n_folds}: train {len(train_rows)}, test {len(test_idx)}", flush=True)
            fold_preds, summary = finetune_fold(
                train_rows, [texts[i] for i in test_idx], cv_dir / f"fold_{k + 1}", **train_overrides
            )
            for i, pred in zip(test_idx, fold_preds):
                ft[i] = pred
            extra["finetuned_folds"].append({"fold": k + 1, **summary})
        preds["finetuned"] = ft
        shutil.rmtree(cv_dir, ignore_errors=True)

    result: dict[str, Any] = {
        "n": len(rows),
        "n_folds": n_folds,
        "seed": seed,
        "label_counts": {label: gold.count(label) for label in LABELS},
        "fold_sizes": [fold_of.count(k) for k in range(n_folds)],
        "systems": {},
    }
    for system in (s for s in SYSTEMS if s in preds):
        folds = []
        for k in range(n_folds):
            idx = [i for i, f in enumerate(fold_of) if f == k]
            m = compute_metrics([gold[i] for i in idx], [preds[system][i] for i in idx])
            folds.append({"fold": k + 1, "n": m["n"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                          "per_class": m["per_class"]})
        pooled = compute_metrics(gold, preds[system])
        result["systems"][system] = {
            "summary": summarise(folds),
            "folds": folds,
            "pooled": {k: pooled[k] for k in ("accuracy", "macro_f1", "per_class", "confusion_matrix")},
        }
    result.update(extra)
    result["seconds"] = round(time.perf_counter() - started, 1)
    result["notes"] = notes

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "cv_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_csv(
        results_dir / "cv_predictions.csv",
        [{"id": row["id"], "headline": row["headline"], "gold": row["label"], "fold": fold_of[i] + 1,
          **{s: preds[s][i] if s in preds else "" for s in SYSTEMS}} for i, row in enumerate(rows)],
        ["id", "headline", "gold", "fold", *SYSTEMS],
    )
    (results_dir / "cv_README.md").write_text(_markdown(result), encoding="utf-8")
    for system in result["systems"]:
        s = result["systems"][system]["summary"]
        print(f"{SYSTEM_NAMES[system]:<34} acc={s['accuracy']['mean']:.3f}±{s['accuracy']['std']:.3f} "
              f"macro-F1={s['macro_f1']['mean']:.3f}±{s['macro_f1']['std']:.3f}", flush=True)
    return result


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Stratified k-fold CV of the 3 headline classifiers.")
    parser.add_argument("--folds", type=int, default=N_FOLDS)
    parser.add_argument("--data-dir", default=None, help="folder holding labelled.csv (default data/headlines)")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--skip-zeroshot", action="store_true")
    parser.add_argument("--skip-finetuned", action="store_true")
    args = parser.parse_args(argv)
    systems = tuple(s for s in SYSTEMS if not getattr(args, f"skip_{s}"))
    cross_validate(args.data_dir, args.results_dir, args.folds, systems=systems)


if __name__ == "__main__":
    main()
