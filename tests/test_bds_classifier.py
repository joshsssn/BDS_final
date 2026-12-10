"""Tests of the headline classifier package (BDS contribution). No network, no paid LLM.

A tiny randomly initialised DistilBERT (1 layer, 32 dims, word-level vocab) stands in for
``distilbert-base-uncased``, so training, prediction and evaluation run end to end on CPU in seconds.
"""

# pylint: disable=redefined-outer-name,unused-argument  # pytest fixtures

import csv
import json
from pathlib import Path

import pytest

from app.llm.client import FakeChatModel
from classifier import baselines, data, evaluate, hub, train
from classifier.predict import HeadlineClassifier, load_classifier

FIELDS = ["id", "headline", "url", "source", "published", "label", "label_method"]
TEMPLATES = {
    "rumour": "{club} in talks to sign {player} from {other}",
    "confirmed": "{club} complete signing of {player} from {other}",
    "denied_collapsed": "{club} move for {player} collapses as {other} reject bid",
    "not_transfer": "{club} beat {other} as {player} scores twice",
}
CLUBS = ["chelsea", "arsenal", "liverpool", "everton", "fulham", "brentford", "wolves", "leeds"]
PLAYERS = ["silva", "kane", "rice", "saka", "palmer", "foden"]


def _rows(n_per_class: int, offset: int = 0) -> list[dict[str, str]]:
    rows = []
    for label, template in TEMPLATES.items():
        for i in range(n_per_class):
            k = i + offset
            headline = template.format(
                club=CLUBS[k % len(CLUBS)], other=CLUBS[(k + 3) % len(CLUBS)], player=PLAYERS[k % len(PLAYERS)]
            )
            rows.append({"id": f"{label[:3]}{k}", "headline": headline, "url": "", "source": "test",
                         "published": "2026-01-01", "label": label, "label_method": "manual"})
    return rows


def _write(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture(scope="module")
def headlines_dir(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("headlines")
    _write(folder / "train.csv", _rows(10))
    _write(folder / "test.csv", _rows(3, offset=20))
    return folder


@pytest.fixture(scope="module")
def tiny_base(tmp_path_factory, headlines_dir) -> Path:
    """A tiny untrained DistilBERT + tokenizer saved locally (replaces the Hub download)."""
    from transformers import (  # pylint: disable=import-outside-toplevel
        BertTokenizerFast,
        DistilBertConfig,
        DistilBertModel,
    )

    folder = tmp_path_factory.mktemp("tiny_base")
    words = sorted({w for rows in (_rows(10), _rows(3, 20)) for r in rows for w in r["headline"].lower().split()})
    (folder / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]) + "\n",
                                      encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(folder / "vocab.txt"), do_lower_case=True)
    tokenizer.save_pretrained(folder)
    config = DistilBertConfig(  # pylint: disable=unexpected-keyword-arg
        vocab_size=len(words) + 5, dim=32, hidden_dim=64, n_layers=1, n_heads=2, max_position_embeddings=64
    )
    DistilBertModel(config).save_pretrained(folder)  # no head, like the Hub checkpoint
    return folder


@pytest.fixture(scope="module")
def trained(tmp_path_factory, headlines_dir, tiny_base) -> tuple[Path, Path, dict]:
    """Train the tiny model once for the whole module."""
    out = tmp_path_factory.mktemp("model")
    results = tmp_path_factory.mktemp("results")
    config = train.TrainConfig(base_model=str(tiny_base), data_dir=str(headlines_dir), output_dir=str(out),
                               results_dir=str(results), epochs=3, patience=5, lr=5e-3, batch_size=8, fp16=False)
    log = train.train(config)
    return out, results, log


# --------------------------------------------------------------------------- data


def test_read_split_rejects_unknown_labels(tmp_path):
    rows = _rows(1)
    rows[0]["label"] = "gossip"
    _write(tmp_path / "train.csv", rows)
    with pytest.raises(ValueError, match="gossip"):
        data.read_split("train", tmp_path)


def test_train_val_split_is_stratified_and_disjoint(headlines_dir):
    rows = data.read_split("train", headlines_dir)
    tr, val = data.train_val_split(rows, 0.1, seed=42)
    assert len(tr) + len(val) == len(rows)
    assert not {r["id"] for r in tr} & {r["id"] for r in val}
    assert {r["label"] for r in val} == set(data.LABELS)  # 4 of 40 rows, one per class
    assert data.train_val_split(rows, 0.1, seed=42)[1] == val  # deterministic


# --------------------------------------------------------------------------- training and prediction


def test_training_never_reads_the_test_split(monkeypatch, tmp_path, tiny_base, headlines_dir):
    read = []
    original = data.read_split
    monkeypatch.setattr(train, "read_split", lambda split, d=None: read.append(split) or original(split, d))
    config = train.TrainConfig(base_model=str(tiny_base), data_dir=str(headlines_dir), output_dir=str(tmp_path / "m"),
                               results_dir=str(tmp_path / "r"), epochs=1, fp16=False)
    train.train(config)
    assert read == ["train"]


def test_train_saves_model_and_log(trained):
    out, results, log = trained
    assert (out / "config.json").exists()
    saved = json.loads((results / "train_log.json").read_text(encoding="utf-8"))
    assert saved["n_train"] == 36 and saved["n_val"] == 4
    assert saved["config"]["seed"] == 42 and saved["config"]["max_len"] == 64
    assert 1 <= log["best_epoch"] <= 3 and len(log["history"]) == 3
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert [config["id2label"][str(i)] for i in range(4)] == list(data.LABELS)


def test_predict_contract(trained):
    out, _, _ = trained
    results = load_classifier(str(out)).classify(["Chelsea in talks to sign Silva", "Leeds beat Fulham"])
    assert len(results) == 2
    for result in results:
        assert set(result) == {"label", "scores"}
        assert set(result["scores"]) == set(data.LABELS)
        assert result["label"] == max(result["scores"], key=result["scores"].get)
        assert abs(sum(result["scores"].values()) - 1) < 1e-2


def test_load_classifier_reports_every_failed_source(tmp_path):
    with pytest.raises(OSError, match="could not load"):
        load_classifier(str(tmp_path / "missing"))


def test_predict_rejects_foreign_labels(tiny_base):
    with pytest.raises(ValueError, match="outside the contract"):
        HeadlineClassifier(str(tiny_base))  # untouched base model has LABEL_0, LABEL_1


# --------------------------------------------------------------------------- metrics and evaluation


def test_compute_metrics():
    gold = ["rumour", "rumour", "confirmed", "not_transfer"]
    pred = ["rumour", "confirmed", "confirmed", "not_transfer"]
    metrics = evaluate.compute_metrics(gold, pred)
    assert metrics["accuracy"] == 0.75
    assert metrics["per_class"]["rumour"] == {"precision": 1.0, "recall": 0.5, "f1": 0.6667, "support": 2}
    assert metrics["per_class"]["denied_collapsed"]["support"] == 0
    assert metrics["confusion_matrix"]["matrix"][0] == [1, 1, 0, 0]


def test_evaluate_writes_all_outputs(trained, headlines_dir, tmp_path):
    out, _, _ = trained
    test_rows = data.read_split("test", headlines_dir)
    data.write_csv(tmp_path / "predictions_zeroshot.csv",
                   [{"id": r["id"], "headline": r["headline"], "pred": "rumour"} for r in test_rows],
                   ["id", "headline", "pred"])
    metrics = evaluate.evaluate(str(out), str(headlines_dir), tmp_path)
    assert set(metrics["systems"]) == {"finetuned", "zeroshot"}
    assert metrics["systems"]["zeroshot"]["accuracy"] == 0.25
    for name in ("metrics.json", "predictions.csv", "errors.csv", "README.md", "confusion_finetuned.png",
                 "confusion_zeroshot.png"):
        assert (tmp_path / name).exists(), name
    with (tmp_path / "predictions.csv").open(encoding="utf-8") as handle:
        header = next(csv.reader(handle))
    assert header == ["id", "headline", "gold", "finetuned", "zeroshot", "llm"]
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "Macro-F1" in readme and "`llm` skipped" in readme


def test_evaluate_skips_stale_predictions_and_reports_overlap(headlines_dir, tmp_path):
    test_rows = data.read_split("test", headlines_dir)
    stale = [{"id": r["id"], "headline": "another headline", "pred": "rumour"} for r in test_rows]
    data.write_csv(tmp_path / "predictions_zeroshot.csv", stale, ["id", "headline", "pred"])
    metrics = evaluate.evaluate(None, str(headlines_dir), tmp_path, skip_finetuned=True)
    assert not metrics["systems"] and metrics["train_test_overlap"] == 0
    assert any("another headline" in n or "stale" in n for n in metrics["notes"])
    leaked = tmp_path / "leaked"
    leaked.mkdir()
    _write(leaked / "train.csv", _rows(10))
    _write(leaked / "test.csv", _rows(3, offset=0))
    assert evaluate.train_test_overlap(data.read_split("test", leaked), str(leaked)) == 12


# --------------------------------------------------------------------------- LLM baseline


def _reply_all(label: str):
    """Scripted reply labelling every numbered headline of the prompt with `label`."""

    def reply(messages):
        n = messages[-1].content.count("\n")
        return json.dumps({str(i): label for i in range(1, n + 1)})

    return reply


def test_parse_llm_labels_tolerates_formats():
    assert baselines.parse_llm_labels('<think>x</think>```json\n{"1": "Rumour", "2": "denied"}```', 2) == {
        0: "rumour", 1: "denied_collapsed"}
    assert baselines.parse_llm_labels('{"labels": ["confirmed", "nonsense"]}', 2) == {0: "confirmed"}
    assert not baselines.parse_llm_labels('{"7": "confirmed"}', 2)


def test_llm_baseline_batches_and_caches(tmp_path):
    texts = [f"headline number {i}" for i in range(30)]
    model = FakeChatModel(script=[_reply_all("rumour"), _reply_all("confirmed")])
    labels, stats = baselines.llm_classify(texts, model=model, batch_size=25, cache_path=tmp_path / "c.json",
                                           workers=1)
    assert len(model.calls) == 2  # 25 + 5 headlines
    assert labels == ["rumour"] * 25 + ["confirmed"] * 5
    assert stats["fallbacks"] == 0 and stats["requested"] == 30

    again = FakeChatModel()
    labels2, stats2 = baselines.llm_classify(texts, model=again, cache_path=tmp_path / "c.json")
    assert labels2 == labels and not again.calls and stats2["cached"] == 30


def test_llm_baseline_retries_missing_then_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(baselines.time, "sleep", lambda _: None)
    texts = ["a b", "c d", "e f", "g h"]
    script = [json.dumps({"1": "rumour", "2": "confirmed"})] + ["not json"] * 20
    model = FakeChatModel(script=script)
    labels, stats = baselines.llm_classify(texts, model=model, cache_path=tmp_path / "c.json", retries=1, workers=1)
    assert labels[:2] == ["rumour", "confirmed"]
    assert labels[2:] == [baselines.FALLBACK_LABEL] * 2 and stats["fallbacks"] == 2
    cache = json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))
    assert len(cache) == 2  # failures are not cached, so a rerun asks again


def test_prompt_lists_every_class():
    for label in data.LABELS:
        assert label in baselines.SYSTEM_PROMPT
    assert set(baselines.HYPOTHESES) == set(data.LABELS)


# --------------------------------------------------------------------------- model card


def test_model_card_uses_logs_and_metrics(trained, headlines_dir):
    _, results, _ = trained
    evaluate.evaluate(str(trained[0]), str(headlines_dir), results)
    card = hub.model_card(results)
    assert card.startswith("---\n") and "base_model:" in card
    assert "## Results on the held-out test split" in card and "## Limitations" in card
    for label in data.LABELS:
        assert f"`{label}`" in card


# --------------------------------------------------------------------------- cross-validation
def test_cross_validate_holds_out_every_headline_once(tmp_path, tiny_base):
    from classifier import cross_validate  # pylint: disable=import-outside-toplevel

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write(data_dir / "labelled.csv", _rows(5))
    cv_dir, results = tmp_path / "cv", tmp_path / "results"
    out = cross_validate.cross_validate(
        data_dir=str(data_dir), results_dir=results, n_folds=3, cv_dir=cv_dir,
        zeroshot_fn=lambda texts: ["not_transfer"] * len(texts),
        llm_fn=lambda texts: (["rumour"] * len(texts), {"requested": 0, "calls_batches": 0, "fallbacks": 0}),
        base_model=str(tiny_base), epochs=1, batch_size=8, fp16=False,
    )
    assert out["n"] == 20 and sum(out["fold_sizes"]) == 20 and len(out["fold_sizes"]) == 3
    assert set(out["systems"]) == {"finetuned", "zeroshot", "llm"}
    for system in out["systems"].values():
        assert len(system["folds"]) == 3
        assert sum(sum(row) for row in system["pooled"]["confusion_matrix"]["matrix"]) == 20
        assert set(system["summary"]["per_class_f1"]) == set(data.LABELS)
    assert out["systems"]["llm"]["pooled"]["accuracy"] == 0.25  # always "rumour", 5 of 20
    assert not cv_dir.exists()  # fold models deleted
    with (results / "cv_predictions.csv").open(encoding="utf-8") as handle:
        assert all(row["finetuned"] in data.LABELS for row in csv.DictReader(handle))
    assert (results / "cv_metrics.json").exists() and "±" in (results / "cv_README.md").read_text(encoding="utf-8")
