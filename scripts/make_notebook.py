"""Build the reproducible notebook of the Business Data Science final project: `bds_final.ipynb`.

The notebook is generated from this file (with nbformat) so that it stays easy to edit, review and regenerate.

Usage:
    python -m scripts.make_notebook                      # write bds_final.ipynb (no outputs)
    python -m scripts.make_notebook --execute OUT.ipynb  # also run a fast copy (every RUN_* flag False) into OUT.ipynb

The saved `bds_final.ipynb` never carries outputs; `--execute` only checks that every cell runs without error with
the artefacts that exist now, and writes the executed copy elsewhere.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "bds_final.ipynb"

FLAGS_CELL = """\
# Run flags: the defaults reproduce every result from the files shipped in the repository.
RUN_COLLECTION = False     # re-collect headlines from live RSS / GDELT (feeds change: we ship the frozen CSV)
RUN_TRAINING = True        # fine-tune DistilBERT and evaluate it (a few minutes on a GPU, longer on CPU)
RUN_LLM_BASELINE = False   # re-query the LLM baseline (needs an API key); False = use the cached results
RUN_CV = False             # rerun the 5-fold cross-validation (~15 min on a GPU); False = saved cv_metrics.json
RUN_RAG_EVAL = False       # re-run the 20-question test set (needs Neo4j + an LLM key); False = cached answers
REBUILD_RAG_INDEX = False  # rebuild the document index even if data/rag_index already exists
"""

FAST_FLAGS = {"RUN_COLLECTION": False, "RUN_TRAINING": False, "RUN_LLM_BASELINE": False,
              "RUN_RAG_EVAL": False, "REBUILD_RAG_INDEX": False, "RUN_CV": False}


def md(text: str):
    return new_markdown_cell(text.strip("\n"))


def code(text: str):
    return new_code_cell(text.strip("\n"))


CELLS = [
    # ------------------------------------------------------------------ 0. Overview
    md(r"""
# Football Scout Assistant: GraphRAG, document RAG and a fine-tuned headline classifier

Business Data Science final project (AIDAMS). Josh Soussan, Edouard Souied, Raphael Hazan, Nicolas Salapete.

Scouts ask three kinds of questions: **facts** (which players fit a profile and budget, where a club sells),
**rules** (what FIFA and UEFA allow) and **news** (which headlines are real moves). The assistant answers the first
from a Neo4j knowledge graph (GraphRAG), the second from an embedding index over regulations and Wikipedia pages
(document RAG), routes each question to the right source, cites its evidence and refuses when neither holds the
answer. A fine-tuned DistilBERT tags transfer headlines as *rumour*, *confirmed*, *denied / collapsed* or
*not a transfer*.

**What is new compared with our Graph Databases project.** That project built the Neo4j transfer graph, its
ingestion, the graph tools and the LangGraph agent with its claim verifier. Everything evaluated in this notebook is
new: the labelled headline dataset and the fine-tuned classifier (with two baselines), the document corpus and its
RAG index, the router between graph and documents, the new 20-question test set covering both, and the Gradio demo.
The graph part is reused as a component and only evaluated through the new test set.

**How to run.** Locally, from the repository root, with the project's virtual environment:

1. `python -m venv .venv` then `.venv/Scripts/pip install -r requirements.txt` (Linux / macOS: `.venv/bin/pip`).
2. Optional, for sections 5 and 6 live: start Neo4j with the real graph, `python -m scripts.start_demo --no-browser`
   (Docker, bolt port 7690), and put an LLM key in `.env` (`LLM_PROVIDER`, `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`).
3. *Run all*. Without Neo4j or a key, the notebook shows the cached answers instead of failing.

The flags below choose what is recomputed. Every artefact the notebook needs is in the repository (headlines,
documents, results); a missing artefact prints a message instead of an error.
"""),
    code(FLAGS_CELL),
    # ------------------------------------------------------------------ 1. Setup
    md(r"""
## 1. Setup

Paths, helper functions, environment check (keys are reported as set / not set, never printed), library versions
and GPU.
"""),
    code(r'''
import contextlib
import importlib
import importlib.util
import json
import os
import platform
import socket
import subprocess
import sys
import time
import warnings
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="IProgress not found")  # tqdm without ipywidgets
pd.set_option("display.max_colwidth", 120)
pd.set_option("display.width", 160)

# Repository root: the folder holding this notebook (it is run from there).
ROOT = Path.cwd()
while not (ROOT / "requirements.txt").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
print("Repository root:", ROOT.name)


def missing(what: str, hint: str = "") -> None:
    """Print a clear message for an artefact or service that is not available."""
    print(f"[not available] {what}" + (f"\n  -> {hint}" if hint else ""))


@contextlib.contextmanager
def guard(what: str):
    """Run a block; on any error, print it and carry on (the notebook never stops half-way)."""
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - a notebook cell must not crash the run
        print(f"[skipped] {what}: {type(exc).__name__}: {exc}")


def has_module(name: str) -> bool:
    """True when `name` can be imported (a module of this repository or a library)."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def read_csv(rel: str) -> pd.DataFrame | None:
    path = ROOT / rel
    if not path.exists():
        missing(rel)
        return None
    return pd.read_csv(path)


def read_json(rel: str):
    path = ROOT / rel
    if not path.exists():
        missing(rel)
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(rel: str) -> pd.DataFrame | None:
    path = ROOT / rel
    if not path.exists():
        missing(rel)
        return None
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(rows)


def run_module(module: str, *args: str) -> int:
    """Run `python -m module args` from the repository root and stream its output here."""
    if not has_module(module):
        missing(f"module {module}")
        return 1
    print("$ python -m", module, *args, flush=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen([sys.executable, "-m", module, *args], cwd=ROOT, env=env, text=True,
                            encoding="utf-8", errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in proc.stdout:
        print(line, end="")
    code = proc.wait()
    print(f"[exit code {code}]")
    return code


def port_open(host: str, port: int, timeout: float = 1.0) -> bool:
    with contextlib.suppress(OSError), socket.create_connection((host, port), timeout=timeout):
        return True
    return False


def show_image(rel_or_path) -> None:
    path = Path(rel_or_path)
    path = path if path.is_absolute() else ROOT / path
    if path.exists():
        print(path.relative_to(ROOT).as_posix())
        display(Image(filename=str(path), width=480))
    else:
        missing(str(rel_or_path))
'''),
    code(r'''
# Environment: which variables are set (values are never printed).
def dotenv_keys(path: Path = ROOT / ".env") -> dict[str, bool]:
    keys = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                keys[key.strip()] = bool(value.strip())
    return keys


env_file = dotenv_keys()
print(".env present:", (ROOT / ".env").exists())
for key in ["LLM_PROVIDER", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LLM_BASE_URL", "HF_TOKEN", "NEO4J_URI"]:
    print(f"  {key:18s} set: {bool(os.environ.get(key)) or env_file.get(key, False)}")

NEO4J_OK = False
LLM_OK = False
with guard("settings"):
    from app.config import get_settings

    settings = get_settings()
    # The demo Neo4j (python -m scripts.start_demo) listens on bolt port 7690: use it when the configured one is down.
    host_port = settings.neo4j_uri.split("://")[-1].split("/")[0]
    host, _, port = host_port.partition(":")
    if not port_open(host or "localhost", int(port or 7687)) and port_open("localhost", 7690):
        os.environ.update(NEO4J_URI="bolt://localhost:7690", NEO4J_USER="neo4j", NEO4J_PASSWORD="demopassword")
        get_settings.cache_clear()
        settings = get_settings()
        print("Configured Neo4j is down; using the demo container on bolt://localhost:7690")
    provider = settings.llm_provider.strip().lower()
    LLM_OK = (provider == "anthropic" and bool(settings.anthropic_api_key)) or (
        provider == "openai_compatible" and bool(settings.llm_base_url))
    print("LLM provider:", provider, "| usable:", LLM_OK)
    print("Neo4j URI:", settings.neo4j_uri)
    from neo4j import GraphDatabase

    with GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password),
                              connection_timeout=3) as driver:
        driver.verify_connectivity()
        records, _, _ = driver.execute_query("MATCH (p:Player) RETURN count(p) AS n", database_=settings.neo4j_database)
        NEO4J_OK = True
        print(f"Neo4j reachable: {records[0]['n']:,} Player nodes")
if not NEO4J_OK:
    print("Neo4j not reachable: sections 5 and 6 will show cached answers.")
'''),
    code(r'''
# Versions and hardware.
print("Python", platform.python_version(), "|", platform.platform())
from importlib.metadata import PackageNotFoundError, version

for lib in ["torch", "transformers", "sentence-transformers", "scikit-learn", "duckdb", "neo4j", "langgraph",
            "langchain-core", "pandas"]:
    try:
        print(f"  {lib:22s} {version(lib)}")
    except PackageNotFoundError:
        print(f"  {lib:22s} not installed")
with guard("GPU check"):
    import torch

    GPU = torch.cuda.is_available()
    print("GPU:", torch.cuda.get_device_name(0) if GPU else "none (CPU only: training is slower)")
'''),
    # ------------------------------------------------------------------ 2. Data
    md(r"""
## 2. Data

Three public sources, all shipped in the repository or downloaded by a script:

| Source | Used by | Licence |
| --- | --- | --- |
| [transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets): players, clubs, transfers, valuations | GraphRAG (Neo4j graph) | CC0 |
| FIFA / UEFA regulations and English Wikipedia pages (`data/docs`) | document RAG | official public texts (linked) / CC BY-SA 4.0 |
| Transfer headlines from RSS feeds and GDELT (`data/headlines`), labelled by us | fine-tuning | headline + URL only |
"""),
    md(r"""
### 2.1 Transfermarkt scope

The same scope as the graph ingestion (`scripts/seed_data.py`): league games of the 7 competitions from the 2015
season on. Per league: seasons, games, clubs, distinct players who appeared, and transfers *into* a club of that
league since 1 January 2015. (`make data` or `python -m scripts.start_demo` downloads the DuckDB file.)
"""),
    code(r'''
SCOPE = ["GB1", "ES1", "IT1", "L1", "FR1", "PO1", "NL1"]
FROM_SEASON = 2015
DUCKDB = ROOT / "data" / "transfermarkt-datasets.duckdb"

SCOPE_SQL = """
WITH g AS (
    SELECT * FROM games
    WHERE competition_id IN (SELECT unnest($scope)) AND TRY_CAST(season AS INTEGER) >= $from_season
),
league_clubs AS (
    SELECT DISTINCT competition_id, club_id FROM (
        SELECT competition_id, home_club_id AS club_id FROM g UNION ALL SELECT competition_id, away_club_id FROM g)
),
players AS (
    SELECT g.competition_id, count(DISTINCT a.player_id) AS players
    FROM appearances a JOIN g USING (game_id) GROUP BY 1
),
arrivals AS (
    SELECT c.competition_id, count(*) AS transfers_in
    FROM transfers t JOIN league_clubs c ON c.club_id = t.to_club_id
    WHERE t.transfer_date >= make_date($from_season, 1, 1) GROUP BY 1
)
SELECT g.competition_id AS code, any_value(comp.name) AS league,
       min(TRY_CAST(g.season AS INTEGER)) AS first_season, max(TRY_CAST(g.season AS INTEGER)) AS last_season,
       count(*) AS games,
       (SELECT count(*) FROM league_clubs lc WHERE lc.competition_id = g.competition_id) AS clubs,
       any_value(players.players) AS players, any_value(arrivals.transfers_in) AS transfers_in
FROM g
JOIN competitions comp USING (competition_id)
LEFT JOIN players USING (competition_id)
LEFT JOIN arrivals USING (competition_id)
GROUP BY g.competition_id
ORDER BY games DESC
"""

if not DUCKDB.exists():
    missing("data/transfermarkt-datasets.duckdb", "run `make data` (or python -m scripts.start_demo) to download it")
else:
    with guard("Transfermarkt summary"):
        import duckdb

        with duckdb.connect(str(DUCKDB), read_only=True) as con:
            scope_df = con.execute(SCOPE_SQL, {"scope": SCOPE, "from_season": FROM_SEASON}).df()
            totals = con.execute(
                """WITH g AS (SELECT game_id FROM games WHERE competition_id IN (SELECT unnest($scope))
                              AND TRY_CAST(season AS INTEGER) >= $from_season)
                   SELECT count(DISTINCT a.player_id) AS players FROM appearances a JOIN g USING (game_id)""",
                {"scope": SCOPE, "from_season": FROM_SEASON},
            ).fetchone()
        display(scope_df)
        print(f"Total: {scope_df.games.sum():,} league games, {scope_df.clubs.sum():,} club-league pairs, "
              f"{totals[0]:,} distinct players with at least one appearance.")
'''),
    md(r"""
### 2.2 Document corpus (document RAG)

`data/docs/manifest.csv` lists every document with its source URL, licence and kind (regulation or Wikipedia page).
The regulations are official public texts: we link them and keep the extracted text for the index.
"""),
    code(r'''
manifest = read_csv("data/docs/manifest.csv")
if manifest is not None:
    with guard("corpus statistics"):
        def words(doc_id: str) -> int:
            path = ROOT / "data" / "docs" / f"{doc_id}.txt"
            return len(path.read_text(encoding="utf-8").split()) if path.exists() else 0

        manifest["words"] = manifest["doc_id"].map(words)
        per_kind = manifest.groupby("kind").agg(documents=("doc_id", "count"), words=("words", "sum"),
                                                median_words=("words", "median"))
        display(per_kind)
        print(f"{len(manifest)} documents, {manifest.words.sum():,} words in total.")
        display(manifest.sort_values("words", ascending=False)[["doc_id", "kind", "words", "license"]].head(8))
'''),
    md(r"""
### 2.3 Headline dataset (fine-tuning)

`classifier/collect_headlines.py` collected English football headlines from RSS feeds (Guardian, BBC Sport, Sky
Sports, ...) and the GDELT API into `raw.csv`. Each headline was pre-labelled by an LLM and checked by hand into
4 classes; `disagreements.csv` lists the headlines where the two labels differed. The test split (20 %) is never
used for training or model selection.
"""),
    code(r'''
if RUN_COLLECTION:
    run_module("classifier.collect_headlines")  # live feeds: the result will differ from the shipped raw.csv
else:
    print("RUN_COLLECTION=False: using the frozen data/headlines/raw.csv")

raw = read_csv("data/headlines/raw.csv")
labelled = read_csv("data/headlines/labelled.csv")
train_df = read_csv("data/headlines/train.csv")
test_df = read_csv("data/headlines/test.csv")
if raw is not None:
    print(f"\nraw.csv: {len(raw):,} headlines from {raw.source.nunique()} sources")
'''),
    code(r'''
if labelled is None:
    missing("labelled headlines", "produced by the labelling step (data/headlines/labelled.csv)")
else:
    with guard("headline statistics"):
        splits = {"labelled": labelled, "train": train_df, "test": test_df}
        counts = pd.DataFrame({name: df.label.value_counts() for name, df in splits.items() if df is not None})
        counts.loc["total"] = counts.sum()
        display(counts.fillna(0).astype(int))

        fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
        labelled.label.value_counts().plot.barh(ax=axes[0], color="#4C72B0", title="Class counts (labelled)")
        labelled.source.value_counts().head(10).plot.barh(ax=axes[1], color="#55A868", title="Top 10 sources")
        for ax in axes:
            ax.invert_yaxis()
        plt.tight_layout()
        plt.show()
        if "label_method" in labelled:
            print("Label method:", labelled.label_method.value_counts().to_dict())
'''),
    code(r'''
# Annotation agreement: LLM pre-label versus the hand-checked label.
disagreements = read_csv("data/headlines/disagreements.csv")
if disagreements is not None and labelled is not None:
    with guard("annotation agreement"):
        n_dis, n_lab = len(disagreements), len(labelled)
        print(f"{n_dis} disagreements out of {n_lab} labelled headlines -> raw agreement {1 - n_dis / n_lab:.1%}")
        label_cols = [c for c in disagreements.columns if "label" in c.lower() and c != "label_method"]
        if len(label_cols) >= 2:
            print(f"Disagreement pairs ({label_cols[0]} -> {label_cols[1]}):")
            display(pd.crosstab(disagreements[label_cols[0]], disagreements[label_cols[1]]))
        display(disagreements.head(8))
'''),
    # ------------------------------------------------------------------ 3. Fine-tuning
    md(r"""
## 3. Fine-tuning: transfer headline classifier

Three systems are compared on the same headlines (accuracy and macro-F1, the main metric because the classes are
imbalanced). The main result is a stratified 5-fold cross-validation over all labelled headlines
(`classifier/cross_validate.py`, `results/classifier/cv_README.md`); the single held-out test split is secondary:

1. **Fine-tuned DistilBERT** (`classifier/train.py`): `distilbert-base-uncased`, class-weighted cross-entropy,
   early stopping on a validation set carved out of the training split.
2. **Zero-shot base model** (`classifier/baselines.py`): no training, an NLI model scores one hypothesis per class.
3. **Plain LLM prompt** (`classifier/baselines.py`): the class definitions in a prompt, one answer per headline.

`RUN_TRAINING=True` runs the whole pipeline (`python -m classifier.run_all`: train, zero-shot, evaluate);
`RUN_LLM_BASELINE=True` also re-queries the LLM (otherwise its saved predictions in `results/classifier` are used).
"""),
    code(r'''
# classifier.run_all = train -> zero-shot baseline -> (LLM baseline) -> evaluate on test.csv.
# The LLM baseline's predictions (results/classifier/predictions_llm.csv) are shipped, so evaluate reuses them.
pipeline_args = [] if RUN_TRAINING else ["--skip-train", "--skip-zeroshot"]
if RUN_LLM_BASELINE:
    pipeline_args.append("--with-llm")
if RUN_TRAINING or RUN_LLM_BASELINE:
    if (ROOT / "data" / "headlines" / "train.csv").exists():
        start = time.time()
        run_module("classifier.run_all", *pipeline_args)
        print(f"Pipeline: {time.time() - start:.0f} s")
    else:
        missing("data/headlines/train.csv", "the labelled splits are needed to train")
else:
    print("RUN_TRAINING=False: showing the saved results in results/classifier")
'''),
    code(r'''
# Main classifier result: stratified 5-fold cross-validation over all labelled headlines (mean +- sd over folds).
# RUN_CV=True reruns it (about 15 min on a GPU: 5 fine-tunings; the LLM baseline reuses its cache).
if RUN_CV:
    run_module("classifier.cross_validate")
cv = read_json("results/classifier/cv_metrics.json")
if cv is None:
    missing("cross-validation results", "run python -m classifier.cross_validate")
else:
    with guard("cross-validation table"):
        print(f"{cv['n_folds']}-fold CV over {cv['n']} headlines {cv.get('label_counts', '')}")
        cv_rows = {}
        for s, block in cv["systems"].items():
            summ = block["summary"]
            row = {"accuracy": f"{summ['accuracy']['mean']:.3f} +- {summ['accuracy']['std']:.3f}",
                   "macro_f1": f"{summ['macro_f1']['mean']:.3f} +- {summ['macro_f1']['std']:.3f}"}
            row.update({f"F1 {c}": f"{v['mean']:.2f} +- {v['std']:.2f}" for c, v in summ["per_class_f1"].items()})
            row["macro_f1 per fold"] = [round(f["macro_f1"], 3) for f in block.get("folds", [])]
            cv_rows[SYSTEM_NAMES.get(s, s)] = row
        display(pd.DataFrame(cv_rows).T)
        print("The single held-out split below is a secondary number (used by the demo and the model card).")
'''),
    code(r'''
SYSTEM_NAMES = {"finetuned": "Fine-tuned DistilBERT", "zeroshot": "Zero-shot NLI (base model)",
                "llm": "Plain LLM prompt"}
metrics = read_json("results/classifier/metrics.json")
if metrics is None:
    missing("classifier metrics", "run with RUN_TRAINING=True (or python -m classifier.run_all)")
else:
    with guard("metrics table"):
        systems = metrics.get("systems", {})
        print(f"Test split: {metrics.get('n_test')} headlines {metrics.get('test_label_counts', '')}")
        summary = pd.DataFrame({
            SYSTEM_NAMES.get(s, s): {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                                     **{f"F1 {c}": v["f1"] for c, v in m.get("per_class", {}).items()}}
            for s, m in systems.items()
        }).T
        display(summary.round(3))
        if len(summary):
            summary[["accuracy", "macro_f1"]].plot.barh(figsize=(7, 2.6), xlim=(0, 1), title="Test split")
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.show()
        for note in metrics.get("notes", []):
            print("note:", note)
        if metrics.get("finetuned_training"):
            print("fine-tuning:", metrics["finetuned_training"])
'''),
    code(r'''
# Confusion matrices on the test split.
pngs = sorted((ROOT / "results" / "classifier").glob("*confusion*.png"))
if not pngs:
    missing("confusion matrices (results/classifier/*confusion*.png)", "produced by python -m classifier.evaluate")
for png in pngs:
    show_image(png)
'''),
    code(r'''
# Misclassified test headlines of the fine-tuned model.
preds = read_csv("results/classifier/predictions.csv")
if preds is not None:
    with guard("misclassified examples"):
        # predictions.csv: id, headline, gold, finetuned, zeroshot, llm (empty when a system was skipped)
        others = [s for s in ["zeroshot", "llm"] if s in preds.columns and preds[s].notna().any()]
        if "finetuned" not in preds.columns or preds["finetuned"].isna().all():
            missing("fine-tuned predictions in predictions.csv")
        else:
            wrong = preds[preds.gold != preds.finetuned]
            print(f"{len(wrong)} / {len(preds)} test headlines misclassified by the fine-tuned model")
            print("Most frequent confusions (gold -> predicted):")
            display(wrong.groupby(["gold", "finetuned"]).size().sort_values(ascending=False).head(6).to_frame("n"))
            display(wrong[["headline", "gold", "finetuned", *others]].head(15))
            for s in others:  # headlines the fine-tuned model gets right and a baseline gets wrong
                gain = ((preds.finetuned == preds.gold) & (preds[s] != preds.gold)).sum()
                loss = ((preds.finetuned != preds.gold) & (preds[s] == preds.gold)).sum()
                print(f"vs {SYSTEM_NAMES[s]}: fine-tuned right / {s} wrong = {gain}, the reverse = {loss}")
'''),
    code(r'''
# Try the classifier on new headlines (proposal example first).
HEADLINES = [
    "Chelsea in talks to sign Benfica midfielder",
    "Arsenal complete signing of Brazilian winger on five-year deal",
    "Barcelona pull out of move for striker after failed medical",
    "Manager praises young defender after Champions League win",
]
if not has_module("classifier.predict"):
    missing("classifier.predict")
else:
    with guard("classifier inference"):
        from classifier.predict import load_classifier

        # The model just trained (models/headline-classifier) if present, else the published Hub model.
        local = ROOT / "models" / "headline-classifier"
        model = load_classifier(str(local) if (local / "config.json").exists() else None)
        src = Path(str(model.source))
        print("model:", src.relative_to(ROOT).as_posix() if src.is_absolute() and ROOT in src.parents else model.source)
        for headline, result in zip(HEADLINES, model.classify(HEADLINES)):
            top = max(result["scores"].values()) if result.get("scores") else float("nan")
            print(f"{result['label']:17s} {top:.2f}  {headline}")
'''),
    # ------------------------------------------------------------------ 4. Document RAG
    md(r"""
## 4. Document RAG

The documents are split into chunks (by section), embedded, and stored in `data/rag_index`. A query is embedded
the same way and the closest chunks are returned with their document, section and source URL, so every claim of
an answer can cite its passage. The index is built once (about a minute on CPU) and reused.
"""),
    code(r'''
INDEX_DIR = ROOT / "data" / "rag_index"
RAG_OK = False
if not has_module("rag.index") or not has_module("rag.retrieve"):
    missing("rag.index / rag.retrieve modules")
else:
    with guard("RAG index"):
        from rag.index import build_index

        # Incremental: an index that matches the corpus is reused; force=True re-embeds everything.
        start = time.time()
        meta = build_index(docs_dir="data/docs", out_dir="data/rag_index", force=REBUILD_RAG_INDEX)
        print(f"Index ready in {time.time() - start:.0f} s")
        for key, value in (meta or {}).items():
            if not isinstance(value, (dict, list)):
                print(f"  {key}: {value}")
        RAG_OK = True
'''),
    code(r'''
QUERIES = [
    "Can a player be registered with three clubs in one season?",
    "What is the maximum service fee a football agent can charge?",
    "What did the Bosman ruling change for out-of-contract players?",
]
if RAG_OK:
    with guard("retrieval"):
        from rag.retrieve import search

        for query in QUERIES:
            display(Markdown(f"**Query:** {query}"))
            hits = search(query, k=3)
            for rank, hit in enumerate(hits, 1):
                text = " ".join(str(hit.get("text", "")).split())[:350]
                print(f"  {rank}. [{hit.get('score', 0):.3f}] {hit.get('title')} | {hit.get('section')}"
                      f"\n     {text}...\n     {hit.get('source_url')}")
            print()
else:
    missing("retrieval demo", "the RAG index is not available")
'''),
    # ------------------------------------------------------------------ 5. GraphRAG + router
    md(r"""
## 5. GraphRAG and the router

`app.agent.service.ask(question)` is the single entry point. A router sends each question to the **graph** (facts:
the LangGraph agent plans calls to parameterised Neo4j tools and cites graph ids such as `Player:...`), to the
**documents** (rules: retrieved passages), or refuses when neither source can answer. A deterministic verifier
removes any claim whose ids or figures are not in the retrieved evidence.

Below, the proposal's examples. The three questions run live when Neo4j and an LLM key are available; otherwise the
cached answers of the test set (section 6) are shown when the same question is in it. The headline example is
classified in section 3.
"""),
    code(r'''
# The proposal's three questions are flagged `proposal_example` in the test set (with their expected answer).
questions = read_jsonl("eval/questions.jsonl")
if questions is not None and "proposal_example" in questions.columns:
    EXAMPLES = questions[questions.proposal_example.fillna(False).astype(bool)].to_dict("records")
else:
    EXAMPLES = [{"id": None, "question": q, "expected_answer": None} for q in [
        "Which left-backs under 23 are valued below €10M in the Premier League?",
        "Can a player be registered with three clubs in one season?",
        "What fee did Real Madrid pay Tottenham in 2013?",
    ]]


def show_answer(example: dict, result: dict) -> None:
    display(Markdown(f"**Q ({example.get('id') or 'example'}):** {example['question']}"))
    if example.get("expected_answer"):
        print("expected:", example["expected_answer"])
    print(f"route: {result.get('route')} | refused: {result.get('refused')} | latency: {result.get('latency_s', 'n/a')} s")
    print("answer:", result.get("answer"))
    citations = result.get("citations") or []
    for cite in citations[:8]:
        print("  cite:", cite if not isinstance(cite, dict) else {k: v for k, v in cite.items() if k != "text"})
    tools = [t.get("tool", t.get("name")) if isinstance(t, dict) else str(t) for t in result.get("tool_calls") or []]
    if tools:
        print("  tool calls:", tools)
    print()


LIVE = NEO4J_OK and LLM_OK and has_module("app.agent.service")
cached = read_jsonl("results/rag_eval_v2/answers.jsonl") if not LIVE else None
if LIVE:
    from app.agent.service import ask

    for example in EXAMPLES:
        with guard(f"ask({example['question']!r})"):
            show_answer(example, ask(example["question"]))
elif cached is None:
    missing("live answers and cached answers",
            "start Neo4j (python -m scripts.start_demo --no-browser) and set an LLM key, or run eval/run_eval.py")
else:
    reasons = [name for name, ok in [("Neo4j", NEO4J_OK), ("LLM key", LLM_OK),
                                     ("app.agent.service", has_module("app.agent.service"))] if not ok]
    print(f"Not available: {', '.join(reasons)}. Showing cached answers from results/rag_eval_v2/answers.jsonl (v2 final run)\n")
    for example in EXAMPLES:
        match = cached.iloc[0:0]
        if example.get("id") and "id" in cached.columns:
            match = cached[cached["id"] == example["id"]]
        if not len(match) and "question" in cached.columns:
            match = cached[cached["question"].astype(str).str.strip().str.lower() == example["question"].lower()]
        if len(match):
            row = match.iloc[0].to_dict()
            show_answer(example, row["response"] if isinstance(row.get("response"), dict) else row)
        else:
            missing(f"cached answer for: {example['question']}")
'''),
    # ------------------------------------------------------------------ 6. RAG test set
    md(r"""
## 6. RAG test set

20 questions on the real data with expected answers (`eval/questions.jsonl`), 5 of them with no answer in our data,
and a fresh held-out set of 10 written after the fixes (`eval/questions_fresh.jsonl`). For each question we check the
answer, the citations and the refusal. The table below is the report's §3.2 table: v1 (first run), v2 after generic
fixes (before / after a crash fix), fresh set (before / after the crash fix). `RUN_RAG_EVAL=True` re-runs the 20
questions through `ask()` (needs Neo4j and an LLM key, written to `results/rag_eval`); otherwise the cached answers
and scores are loaded and the per-question detail is that of the v2 final run.
"""),
    code(r"""
# eval.run_eval writes answers.jsonl (one response per question), metrics.json (scores) and report.md.
EVAL_DIR = "results/rag_eval_v2"  # v2 final run; a live rerun goes to results/rag_eval
if RUN_RAG_EVAL:
    if NEO4J_OK and LLM_OK:
        run_module("eval.run_eval")
        EVAL_DIR = "results/rag_eval"
    else:
        missing("live evaluation", "needs Neo4j and an LLM key; showing the cached results instead")

questions = read_jsonl("eval/questions.jsonl")
eval_metrics = read_json(f"{EVAL_DIR}/metrics.json")
if questions is not None:
    print(f"{len(questions)} questions by category:", questions.category.value_counts().to_dict(),
          "| answerable:", questions.answerable.value_counts().to_dict())


def rate_cell(block: dict) -> str:
    return f"{block['correct']}/{block['total']} ({block['rate']:.0%})" if block.get("total") else "n/a"


if eval_metrics is None:
    missing("RAG evaluation results", "run python -m eval.run_eval (needs Neo4j and an LLM key)")
else:
    with guard("summary table"):
        if eval_metrics.get("dry_run"):
            print("WARNING: these results come from a dry run (fake assistant)")
        scopes = {"all": eval_metrics["overall"], **eval_metrics.get("by_category", {})}
        display(pd.DataFrame({
            scope: {"questions": b["questions"], "correct answers": rate_cell(b["answer"]),
                    "correct citations": rate_cell(b["citations"]), "correct refusals": rate_cell(b["refusal"]),
                    "LLM judge": rate_cell(b.get("judge", {})),
                    "latency p50 / p95 (s)": f"{b.get('latency_p50_s')} / {b.get('latency_p95_s')}"}
            for scope, b in scopes.items()
        }).T)

RUNS = {"v1": "results/rag_eval_v1", "v2 before crash fix": "results/rag_eval_v2_before_crash_fix",
        "v2 final": "results/rag_eval_v2", "fresh before crash fix": "results/rag_eval_fresh_before_crash_fix",
        "fresh final": "results/rag_eval_fresh"}
with guard("runs table"):
    runs = {}
    for name, folder in RUNS.items():
        m = read_json(f"{folder}/metrics.json")
        if m is not None:
            o = m["overall"]
            runs[name] = {"questions": o["questions"], "correct answers": rate_cell(o["answer"]),
                          "correct citations": rate_cell(o["citations"]), "correct refusals": rate_cell(o["refusal"]),
                          "latency p50 / p95 (s)": f"{o.get('latency_p50_s')} / {o.get('latency_p95_s')}"}
    print(f"\nAll runs (report section 3.2); per-question detail below is from {EVAL_DIR}:")
    display(pd.DataFrame(runs))
"""),
    code(r"""
# Per-question table, then the failures with the assistant's answer.
if eval_metrics is not None and eval_metrics.get("questions"):
    with guard("per-question table"):
        per_q = pd.DataFrame(eval_metrics["questions"])
        if questions is not None:
            per_q = questions[["id", "question"]].merge(per_q, on="id", how="right")
        checks = ["answer_correct", "citations_correct", "refusal_correct"]
        display(per_q[[c for c in ["id", "category", "question", "route", "refused", *checks, "latency_s"]
                       if c in per_q.columns]])
        failed = per_q[(per_q[checks] == False).any(axis=1)]  # noqa: E712 (None = not applicable)
        print(f"{len(failed)} question(s) with at least one failed check:")
        cached_answers = read_jsonl(f"{EVAL_DIR}/answers.jsonl")
        answers_by_id = {} if cached_answers is None else {
            r["id"]: (r.get("response") or {}).get("answer", "") for r in cached_answers.to_dict("records")}
        for row in failed.to_dict("records"):
            display(Markdown(f"**{row['id']}** ({row['category']}): {row.get('question', '')}"))
            print("  failed:", [c for c in checks if row.get(c) is False])
            if row.get("missing_facts"):
                print("  missing facts:", row["missing_facts"])
            if row.get("missing_citations"):
                print("  missing citations:", row["missing_citations"])
            if row.get("error"):
                print("  error:", row["error"])
            print("  answer:", str(answers_by_id.get(row["id"], ""))[:600])
if (ROOT / EVAL_DIR / "report.md").exists():
    print(f"\nFull report: {EVAL_DIR}/report.md")
"""),
    # ------------------------------------------------------------------ 7. Limits
    md(r"""
## 7. Limits

- **Labels.** Every headline was labelled by two LLM annotators, an LLM adjudicated their disagreements, and a
  human checked 304 labels (all disagreements and a stratified sample); the classes overlap at the edges (a "medical scheduled" story is a rumour until the club announces it), so some test labels are debatable.
- **Distribution shift.** The headlines come from a few weeks of feeds; new phrasing, other outlets or other
  languages will lower the accuracy. Live feeds change, so a new collection gives a different dataset (we ship ours).
- **Small test sets.** The classifier test split and the 20 RAG questions give wide confidence intervals: a single
  question moves the RAG scores by 5 points.
- **Data coverage.** The graph covers 7 leagues from 2015 to the last Transfermarkt snapshot; market values are
  Transfermarkt estimates, and some fees are missing or undisclosed. The assistant refuses outside this scope.
- **Documents.** Regulations change every season; the index holds the editions listed in the manifest, and
  Wikipedia pages can be wrong or outdated. Chunk retrieval can miss an article split across two chunks.
- **LLM.** Answers depend on the LLM provider and are not fully deterministic; the verifier removes unsupported
  claims but cannot add a missing one, so the system can be correct but incomplete.
"""),
]


def build() -> nbformat.NotebookNode:
    nb = new_notebook(cells=CELLS)
    nb.metadata["kernelspec"] = {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    return nb


def fast_copy(nb: nbformat.NotebookNode) -> nbformat.NotebookNode:
    """A copy with every RUN_* flag set to False (for a quick check of the whole notebook)."""
    nb = nbformat.from_dict(nb)
    lines = []
    for line in nb.cells[1].source.splitlines():
        name = line.split("=", 1)[0].strip()
        lines.append(f"{name} = {FAST_FLAGS[name]}" if name in FAST_FLAGS else line)
    nb.cells[1].source = "\n".join(lines)
    return nb


def execute(nb: nbformat.NotebookNode, out: Path, timeout: int = 1800) -> int:
    """Run the notebook with the current interpreter as kernel; return the number of cells with an error output."""
    from nbclient import NotebookClient  # pylint: disable=import-outside-toplevel

    client = NotebookClient(nb, timeout=timeout, kernel_name="python3", allow_errors=True,
                            resources={"metadata": {"path": str(ROOT)}})
    client.execute()
    nbformat.write(nb, out)
    errors = 0
    for index, cell in enumerate(nb.cells):
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                errors += 1
                print(f"cell {index}: {output.get('ename')}: {output.get('evalue')}")
    return errors


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--execute", metavar="OUT", help="also execute a fast copy and write it to OUT")
    args = parser.parse_args(argv)
    nb = build()
    nbformat.validate(nb)
    nbformat.write(nb, NOTEBOOK)
    print(f"Wrote {NOTEBOOK.relative_to(ROOT)} ({len(nb.cells)} cells, no outputs)")
    if args.execute:
        errors = execute(fast_copy(nb), Path(args.execute))
        print(f"Executed copy: {args.execute} | cells with errors: {errors}")
        sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
