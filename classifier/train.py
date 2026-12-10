"""Fine-tune DistilBERT on the labelled transfer headlines (new BDS contribution).

Protocol
--------
* Input: ``data/headlines/train.csv`` only. A stratified 10 % validation set is carved out of it
  (seed 42) for early stopping and model selection. ``test.csv`` is never read here.
* Model: ``distilbert-base-uncased`` + a 4-way classification head
  (rumour, confirmed, denied_collapsed, not_transfer).
* Hyperparameters (defaults, all overridable on the command line):

  ==================  ======================================================
  max_len             64 tokens (headlines are short; >99 % fit)
  batch size          16
  epochs              at most 6, early stopping with patience 2
  optimiser           AdamW, lr 5e-5, weight decay 0.01
  schedule            linear warm-up over 10 % of the steps, then linear decay
  loss                cross-entropy with inverse-frequency class weights
                      (the classes are imbalanced and we select on macro-F1)
  precision           fp16 autocast on CUDA (fits easily in 4 GB VRAM)
  selection           best validation macro-F1 (ties: lower validation loss)
  seed                42 (Python, NumPy, torch)
  ==================  ======================================================

Outputs
-------
* ``models/headline-classifier/``: the selected model and its tokenizer (``save_pretrained``).
* ``results/classifier/train_log.json``: hyperparameters, data sizes, per-epoch losses and
  validation metrics, the selected epoch and the training time.

Usage
-----
    python -m classifier.train                       # train with the defaults
    python -m classifier.train --epochs 4 --lr 3e-5  # change a hyperparameter
    python -m classifier.train --push-to-hub         # then push to Joshssn/football-transfer-headline-classifier
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from classifier.data import (
    BASE_MODEL,
    LABEL2ID,
    LABELS,
    MODEL_DIR,
    RESULTS_DIR,
    SEED,
    read_split,
    rel_to_root,
    train_val_split,
)


@dataclass
class TrainConfig:  # pylint: disable=too-many-instance-attributes
    """Hyperparameters of one training run (saved verbatim in the training log)."""

    base_model: str = BASE_MODEL
    max_len: int = 64
    batch_size: int = 16
    epochs: int = 6
    patience: int = 2
    lr: float = 5e-5  # pylint: disable=invalid-name
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    val_fraction: float = 0.1
    class_weights: bool = True
    fp16: bool = True
    seed: int = SEED
    data_dir: str | None = None
    output_dir: str = str(MODEL_DIR)
    results_dir: str = str(RESULTS_DIR)
    extra: dict[str, Any] = field(default_factory=dict)


def set_seed(seed: int) -> None:
    """Seed every random generator used during training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _batches(rows: list[dict[str, str]], tokenizer, config: TrainConfig, shuffle: bool) -> DataLoader:
    """DataLoader yielding tokenized batches with their label ids."""

    def collate(batch: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        encoded = tokenizer(
            [row["headline"] for row in batch],
            truncation=True,
            max_length=config.max_len,
            padding=True,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([LABEL2ID[row["label"]] for row in batch])
        return dict(encoded)

    generator = torch.Generator().manual_seed(config.seed)
    return DataLoader(rows, batch_size=config.batch_size, shuffle=shuffle, collate_fn=collate, generator=generator)


def _class_weights(rows: list[dict[str, str]]) -> torch.Tensor:
    """Inverse-frequency weights ``n / (k * n_c)``, normalised so that a balanced set gives 1 everywhere."""
    counts = np.array([sum(row["label"] == label for row in rows) for label in LABELS], dtype=float)
    counts = np.maximum(counts, 1.0)
    return torch.tensor(counts.sum() / (len(LABELS) * counts), dtype=torch.float)


@torch.no_grad()
def _evaluate(model, loader: DataLoader, loss_fn, device: torch.device, use_amp: bool) -> dict[str, float]:
    """Loss, accuracy and macro-F1 of ``model`` on ``loader``."""
    model.eval()
    losses, preds, golds = [], [], []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        labels = batch.pop("labels")
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(**batch).logits
        losses.append(loss_fn(logits.float(), labels).item() * len(labels))
        preds += logits.argmax(-1).tolist()
        golds += labels.tolist()
    return {
        "loss": float(sum(losses) / max(len(golds), 1)),
        "accuracy": float(accuracy_score(golds, preds)),
        "macro_f1": float(f1_score(golds, preds, average="macro", labels=list(range(len(LABELS))), zero_division=0)),
    }


def train(config: TrainConfig) -> dict[str, Any]:  # pylint: disable=too-many-locals,too-many-statements
    """Fine-tune, keep the best epoch on validation macro-F1, save the model and the training log.

    Returns the training log (also written to ``<results_dir>/train_log.json``).
    """
    set_seed(config.seed)
    started = time.perf_counter()
    rows = read_split("train", config.data_dir)
    train_rows, val_rows = train_val_split(rows, config.val_fraction, config.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = config.fp16 and device.type == "cuda"
    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.base_model,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id=dict(LABEL2ID),
    ).to(device)

    train_loader = _batches(train_rows, tokenizer, config, shuffle=True)
    val_loader = _batches(val_rows, tokenizer, config, shuffle=False)
    weights = _class_weights(train_rows).to(device) if config.class_weights else None
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    total_steps = len(train_loader) * config.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(config.warmup_ratio * total_steps), total_steps)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    history: list[dict[str, float]] = []
    best_state, best_key, best_epoch, stale = None, (-1.0, 0.0), 0, 0
    for epoch in range(1, config.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            labels = batch.pop("labels")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item() * len(labels)
            seen += len(labels)
        val = _evaluate(model, val_loader, loss_fn, device, use_amp)
        train_loss = running / max(seen, 1)
        history.append({"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val.items()}})
        print(
            f"epoch {epoch}: train_loss={train_loss:.4f} val_loss={val['loss']:.4f} "
            f"val_acc={val['accuracy']:.3f} val_macro_f1={val['macro_f1']:.3f}",
            flush=True,
        )
        key = (val["macro_f1"], -val["loss"])
        if key > best_key:
            best_key, best_epoch, stale = key, epoch, 0
            best_state = copy.deepcopy({name: tensor.detach().cpu() for name, tensor in model.state_dict().items()})
        else:
            stale += 1
            if stale >= config.patience:
                print(f"early stopping after epoch {epoch} (best epoch {best_epoch})", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    counts = {label: sum(row["label"] == label for row in rows) for label in LABELS}
    log = {
        "config": {key: (rel_to_root(value) if key.endswith("_dir") and value else value)
                   for key, value in asdict(config).items() if key != "extra"},
        "device": device.type,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "train_label_counts": counts,
        "class_weights": weights.tolist() if weights is not None else None,
        "history": history,
        "best_epoch": best_epoch,
        "best_val": next((h for h in history if h["epoch"] == best_epoch), None),
        "train_seconds": round(time.perf_counter() - started, 1),
        "model_dir": rel_to_root(output_dir),
    }
    results_dir = Path(config.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"saved model to {output_dir} (best epoch {best_epoch}, val macro-F1 {best_key[0]:.3f})", flush=True)
    return log


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line flags; defaults come from :class:`TrainConfig`."""
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT on the transfer headlines.")
    parser.add_argument("--base-model", default=defaults.base_model)
    parser.add_argument("--max-len", type=int, default=defaults.max_len)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--warmup-ratio", type=float, default=defaults.warmup_ratio)
    parser.add_argument("--val-fraction", type=float, default=defaults.val_fraction)
    parser.add_argument("--no-class-weights", action="store_true", help="plain (unweighted) cross-entropy")
    parser.add_argument("--no-fp16", action="store_true", help="disable fp16 autocast on CUDA")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--data-dir", default=None, help="folder holding train.csv (default data/headlines)")
    parser.add_argument("--output-dir", default=defaults.output_dir)
    parser.add_argument("--results-dir", default=defaults.results_dir)
    parser.add_argument("--push-to-hub", action="store_true", help="push the model and its card to the Hub")
    parser.add_argument("--hub-repo", default=None, help="Hub repo id (default Joshssn/football-transfer-...)")
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    """Build a :class:`TrainConfig` from parsed flags."""
    return TrainConfig(
        base_model=args.base_model,
        max_len=args.max_len,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        val_fraction=args.val_fraction,
        class_weights=not args.no_class_weights,
        fp16=not args.no_fp16,
        seed=args.seed,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        results_dir=args.results_dir,
    )


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    args = parse_args(argv)
    config = config_from_args(args)
    train(config)
    if args.push_to_hub:
        from classifier.hub import push_to_hub  # pylint: disable=import-outside-toplevel

        push_to_hub(config.output_dir, config.results_dir, repo_id=args.hub_repo)


if __name__ == "__main__":
    main()
