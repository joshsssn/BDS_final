"""Shared constants and data helpers for the headline classifier (new BDS contribution).

The labelled headlines live in ``data/headlines/{train,test,labelled}.csv`` with the columns
``id, headline, url, source, published, label, label_method``. Every script of the package reads them
through :func:`read_split`, so the label set and the validation rules are defined once, here.

The test split is only ever read by ``classifier.evaluate`` and ``classifier.baselines``: training and
model selection use ``train.csv`` alone (see :func:`train_val_split`).
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "headlines"
MODEL_DIR = ROOT / "models" / "headline-classifier"
RESULTS_DIR = ROOT / "results" / "classifier"


def rel_to_root(path: str | Path | None) -> str | None:
    """``path`` relative to the repository root (POSIX slashes) when it lies inside it, else unchanged.

    Used for the paths written into result files, so they never carry a local user folder.
    """
    if path is None:
        return None
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except (ValueError, OSError):
        return str(path)

BASE_MODEL = "distilbert-base-uncased"
HUB_REPO = "Joshssn/football-transfer-headline-classifier"
SEED = 42

LABELS: tuple[str, ...] = ("rumour", "confirmed", "denied_collapsed", "not_transfer")
LABEL2ID: dict[str, int] = {label: i for i, label in enumerate(LABELS)}

# One definition per class, shared by the LLM prompt, the zero-shot hypotheses and the model card.
LABEL_DEFINITIONS: dict[str, str] = {
    "rumour": "a possible transfer that is not done: interest, talks, bids, offers, targets, "
    "'set to', 'closing in', medical scheduled but not announced",
    "confirmed": "a transfer, loan or signing that is officially completed or announced",
    "denied_collapsed": "a transfer that is denied, rejected, called off, blocked or has collapsed",
    "not_transfer": "football news that is not about a player moving club (matches, injuries, "
    "managers' comments, finances, other topics)",
}

REQUIRED_COLUMNS = ("id", "headline", "label")


def split_path(split: str, data_dir: str | Path | None = None) -> Path:
    """Path of ``<split>.csv`` in ``data_dir`` (default: env ``HEADLINES_DIR`` or ``data/headlines``)."""
    base = Path(data_dir or os.getenv("HEADLINES_DIR") or DATA_DIR)
    return base / f"{split}.csv"


def read_split(split: str, data_dir: str | Path | None = None) -> list[dict[str, str]]:
    """Read one labelled split, strip the text fields and check every label belongs to :data:`LABELS`.

    Raises:
        FileNotFoundError: the split does not exist.
        ValueError: a required column is missing or a label is unknown.
    """
    path = split_path(split, data_dir)
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [col for col in REQUIRED_COLUMNS if col not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path} is missing the column(s) {missing}")
        rows = [{key: (value or "").strip() for key, value in row.items() if key} for row in reader]
    rows = [row for row in rows if row["headline"]]
    unknown = sorted({row["label"] for row in rows} - set(LABELS))
    if unknown:
        raise ValueError(f"{path} has unknown label(s) {unknown}; expected {list(LABELS)}")
    return rows


def train_val_split(
    rows: list[dict[str, str]], val_fraction: float = 0.1, seed: int = SEED
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Carve a stratified validation set out of the TRAIN rows (the test split is never involved).

    Falls back to a plain random split when a class has fewer than 2 examples (tiny datasets).
    """
    from sklearn.model_selection import train_test_split  # pylint: disable=import-outside-toplevel

    labels = [row["label"] for row in rows]
    stratify = labels if min(labels.count(label) for label in set(labels)) >= 2 else None
    n_val = max(1, round(len(rows) * val_fraction))
    if stratify is not None and n_val < len(set(labels)):
        stratify = None
    train, val = train_test_split(rows, test_size=n_val, random_state=seed, stratify=stratify)
    return list(train), list(val)


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Write ``rows`` to ``path`` (UTF-8, parent folders created)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
