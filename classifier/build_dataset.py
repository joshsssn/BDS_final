"""Build the labelled headline dataset from the two annotators' labels and the adjudications.

Input: `data/headlines/raw.csv` (id, headline, url, source, published) and
`data/headlines/annotations.csv` (id, label_a, label_b, final). Annotator A and annotator B labelled every
headline independently; when they disagreed, an adjudicator chose the final label (see the report).

Output (all in `data/headlines/`):
- `labelled.csv`: every annotated headline except those marked `drop`, with `label_method`
  (`agreed` or `adjudicated`) and `sample` (`rss_random` for the random sample of the live RSS feeds,
  `targeted_archive` for the archived transfer-window feeds that oversample transfer stories on purpose);
- `disagreements.csv`: the headlines where A and B disagreed;
- `train.csv` / `test.csv`: stratified 80/20 split (seed 42), with no normalised duplicate across the two.

Usage: `python -m classifier.build_dataset`
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split

DATA = Path("data/headlines")
RSS_RANDOM_LAST_ID = 1200  # h0001..h1200: random sample of the live RSS feeds (shuffled with seed 42)
# Headlines whose collection path we could not trace to an RSS feed we fetched, from publishers whose robots.txt
# disallows generic agents on "/": excluded from the dataset (see data/headlines/ANNOTATION.md).
EXCLUDED_SOURCES = {"talksport", "football365", "teamtalk"}
FIELDS = ["id", "headline", "url", "source", "published", "label", "label_method", "sample"]


def _norm(text: str) -> str:
    """Normalise a headline for duplicate detection."""
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def _write(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build(data_dir: Path = DATA, seed: int = 42) -> dict:
    """Rebuild labelled/disagreements/train/test from raw.csv and annotations.csv; return statistics."""
    raw = {r["id"]: r for r in csv.DictReader((data_dir / "raw.csv").open(encoding="utf-8"))}
    ann = list(csv.DictReader((data_dir / "annotations.csv").open(encoding="utf-8")))
    labelled, disagreements = [], []
    for a in ann:
        r = raw[a["id"]]
        if a["label_a"] != a["label_b"]:
            disagreements.append({"id": a["id"], "headline": r["headline"], "label_a": a["label_a"],
                                  "label_b": a["label_b"], "final": a["final"]})
        if a["final"] == "drop" or r["source"] in EXCLUDED_SOURCES:
            continue
        labelled.append({**{k: r[k] for k in ("id", "headline", "url", "source", "published")},
                         "label": a["final"],
                         "label_method": "agreed" if a["label_a"] == a["label_b"] else "adjudicated",
                         "sample": "rss_random" if int(a["id"][1:]) <= RSS_RANDOM_LAST_ID else "targeted_archive"})
    _write(data_dir / "labelled.csv", labelled, FIELDS)
    _write(data_dir / "disagreements.csv", disagreements, ["id", "headline", "label_a", "label_b", "final"])

    train, test = train_test_split(labelled, test_size=0.2, random_state=seed,
                                   stratify=[r["label"] for r in labelled])
    train_keys = {_norm(r["headline"]) for r in train}
    moved = [r for r in test if _norm(r["headline"]) in train_keys]
    test = [r for r in test if _norm(r["headline"]) not in train_keys]
    train += moved
    _write(data_dir / "train.csv", train, FIELDS)
    _write(data_dir / "test.csv", test, FIELDS)

    stats = {
        "annotated": len(ann), "dropped": sum(a["final"] == "drop" for a in ann),
        "excluded_sources": sum(raw[a["id"]]["source"] in EXCLUDED_SOURCES and a["final"] != "drop" for a in ann),
        "labelled": len(labelled),
        "moved_duplicates": len(moved),
        "agreement": sum(a["label_a"] == a["label_b"] for a in ann) / len(ann),
        "kappa": cohen_kappa_score([a["label_a"] for a in ann], [a["label_b"] for a in ann]),
        "overall": dict(Counter(r["label"] for r in labelled)),
        "train": dict(Counter(r["label"] for r in train)),
        "test": dict(Counter(r["label"] for r in test)),
        "by_sample": {s: dict(Counter(r["label"] for r in labelled if r["sample"] == s))
                      for s in ("rss_random", "targeted_archive")},
    }
    return stats


if __name__ == "__main__":
    import json

    print(json.dumps(build(), indent=2))
