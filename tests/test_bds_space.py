"""Tests of the Hugging Face Space packaging: Gradio wiring with fake back ends, staging, graph loading helpers.

No network, no LLM, no Neo4j, no Docker: the agent and the classifier are replaced by fakes that follow the shared
contracts (`app.agent.service.ask`, `classifier.predict.classify`).
"""

import json
from datetime import date
from pathlib import Path

import pytest

from space import app as space_app
from space import build_graph_dump, install_gds, load_graph, sync_space

ROOT = Path(__file__).resolve().parents[1]

GRAPH_ANSWER = {
    "answer": "Two left-backs match: **A. Player** (21, Brentford, €8M).",
    "claims": [{"text": "A. Player is 21", "nature": "verified", "evidence_ids": ["Player:123"]}],
    "citations": [
        {"id": "Player:123", "label": "A. Player"},
        {"id": "Club:1148", "label": "Brentford"},
        {"id": "Doc:fifa_rstp_2025#article-5", "label": "FIFA RSTP, Article 5", "url": "https://fifa.example/rstp"},
        {"id": "Transfer:t01", "label": "a [link](javascript:alert(1))"},
    ],
    "refused": False,
    "route": "both",
    "tool_calls": [{"tool": "search_players", "arguments": {"position": "Left-Back"}, "succeeded": True}],
    "latency_s": 3.25,
}
REFUSAL = {
    "answer": "Our data starts in 2015, so I cannot tell what fee was paid in 2013.",
    "claims": [],
    "citations": [],
    "refused": True,
    "route": "none",
    "tool_calls": [],
    "latency_s": 0.4,
}


class Clock:
    """Controllable monotonic clock."""

    def __init__(self, start: float = 1000.0):
        self.value = start

    def __call__(self) -> float:
        return self.value


def fake_ask(result: dict):
    """Fake `ask` returning `result` and recording the questions it received."""
    calls: list[str] = []

    def ask(question: str) -> dict:
        calls.append(question)
        return result

    ask.calls = calls  # type: ignore[attr-defined]
    return ask


def budget(cap: int = 100) -> space_app.DailyBudget:
    return space_app.DailyBudget(cap)


# --------------------------------------------------------------------------------------------- ask the scout


def test_answer_renders_answer_citations_status_and_trace():
    ask = fake_ask(GRAPH_ANSWER)
    clock = Clock()
    answer, citations, status, calls, last = space_app.answer_question(
        "Which left-backs under 23?", None, ask, budget(), now=clock
    )
    assert ask.calls == ["Which left-backs under 23?"]
    assert "A. Player" in answer and "declined" not in answer
    assert "[`Player:123`](https://www.transfermarkt.com/-/profil/spieler/123)" in citations
    assert "[`Club:1148`](https://www.transfermarkt.com/-/startseite/verein/1148)" in citations
    assert "[`Doc:fifa_rstp_2025#article-5`](https://fifa.example/rstp)" in citations
    assert citations.index("Graph evidence") < citations.index("Document passages")
    assert "graph + documents" in status and "3.2 s" in status and "Tool calls:** 1" in status
    assert calls == GRAPH_ANSWER["tool_calls"] and last == clock.value


def test_citation_labels_cannot_inject_links():
    rendered = space_app.render_citations(GRAPH_ANSWER["citations"])
    assert "](javascript:" not in rendered
    assert "\\[link\\]" in rendered


def test_refusal_is_visible():
    answer, citations, status, _, _ = space_app.answer_question("What fee in 2013?", None, fake_ask(REFUSAL), budget())
    assert answer.startswith("> **The assistant declined to answer.**") and "2015" in answer
    assert "Refused:** yes" in status and "none (no source used)" in status
    assert "No citations" in citations


@pytest.mark.parametrize("question", ["", "  ", "ab", "x" * 501])
def test_invalid_questions_never_reach_the_agent(question):
    ask = fake_ask(GRAPH_ANSWER)
    answer, *_, last = space_app.answer_question(question, 5.0, ask, budget())
    assert not ask.calls and last == 5.0 and answer


def test_cooldown_per_session():
    ask = fake_ask(GRAPH_ANSWER)
    clock = Clock()
    *_, last = space_app.answer_question("first question", None, ask, budget(), now=clock)
    clock.value += 5
    answer, *_, still = space_app.answer_question("second question", last, ask, budget(), now=clock)
    assert "Please wait" in answer and still == last and len(ask.calls) == 1
    clock.value += space_app.COOLDOWN_S
    space_app.answer_question("third question", last, ask, budget(), now=clock)
    assert len(ask.calls) == 2


def test_daily_cap_blocks_and_resets():
    cap = space_app.DailyBudget(2, day=date(2026, 1, 1))
    assert cap.take(date(2026, 1, 1)) and cap.take(date(2026, 1, 1))
    assert not cap.take(date(2026, 1, 1))
    assert cap.take(date(2026, 1, 2))
    full = space_app.DailyBudget(0)
    ask = fake_ask(GRAPH_ANSWER)
    answer, *_ = space_app.answer_question("any question", None, ask, full)
    assert "daily question budget" in answer and not ask.calls


def test_agent_failures_are_reported_without_details():
    def broken(_question: str) -> dict:
        raise RuntimeError("secret connection string bolt://user:pw@host")

    def missing(_question: str) -> dict:
        raise ImportError("No module named 'app.agent.service'")

    answer, *_, last = space_app.answer_question("a question", None, broken, budget(), now=Clock())
    assert "RuntimeError" in answer and "bolt://" not in answer and last == 1000.0
    answer, *_ = space_app.answer_question("a question", None, missing, budget())
    assert "not available" in answer


def test_latency_is_measured_when_the_agent_does_not_report_it():
    result = {key: value for key, value in GRAPH_ANSWER.items() if key != "latency_s"}
    _, _, status, _, _ = space_app.answer_question("a question", None, fake_ask(result), budget())
    assert "Latency:**" in status


# --------------------------------------------------------------------------------------------- headline


def test_classify_headline_with_fake_classifier():
    seen: list[list[str]] = []

    def classify(texts: list[str]) -> list[dict]:
        seen.append(texts)
        scores = {"rumour": 0.91, "confirmed": 0.04, "denied_collapsed": 0.03, "not_transfer": 0.02}
        return [{"label": "rumour", "scores": scores}]

    label, probabilities = space_app.classify_headline(" Chelsea in talks to sign Benfica midfielder ", classify)
    assert seen == [["Chelsea in talks to sign Benfica midfielder"]]
    assert label == "**Rumour**"
    assert probabilities == {"Rumour": 0.91, "Confirmed": 0.04, "Denied / collapsed": 0.03, "Not a transfer": 0.02}


def test_classify_headline_validation_and_failures():
    def broken(_texts: list[str]) -> list[dict]:
        raise OSError("model files missing")

    assert space_app.classify_headline("", broken) == ("Please type a headline.", {})
    assert "under" in space_app.classify_headline("x" * 400, broken)[0]
    assert "OSError" in space_app.classify_headline("Some headline", broken)[0]


# --------------------------------------------------------------------------------------------- layout


def test_demo_builds_with_fakes_and_lists_the_proposal_examples():
    demo = space_app.build_demo(ask_fn=fake_ask(GRAPH_ANSWER), classify_fn=lambda texts: [])
    assert demo is not None
    examples = " ".join(space_app.QUESTION_EXAMPLES)
    assert "left-backs under 23" in examples and "three clubs in one season" in examples
    assert "Real Madrid pay Tottenham in 2013" in examples
    assert "Chelsea in talks to sign Benfica midfielder" in space_app.HEADLINE_EXAMPLES


def test_documents_markdown(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("doc_id,title,source_url\nfifa,FIFA RSTP,https://fifa.example\nx,Local note,\n", "utf-8")
    text = space_app.documents_markdown(manifest)
    assert text.startswith("2 documents") and "[FIFA RSTP](https://fifa.example)" in text and "- Local note" in text
    assert "not available" in space_app.documents_markdown(tmp_path / "missing.csv")


# --------------------------------------------------------------------------------------------- packaging


def test_space_card_and_dockerfile_match_space_requirements():
    card = (ROOT / "space" / "README.md").read_text(encoding="utf-8")
    front = card.split("---")[1]
    assert "sdk: docker" in front and "app_port: 7860" in front and "short_description:" in front
    dockerfile = (ROOT / "space" / "Dockerfile").read_text(encoding="utf-8")
    assert "USER 1000" in dockerfile and "EXPOSE 7860" in dockerfile
    assert "torch==" in (ROOT / "space" / "requirements-space.txt").read_text(encoding="utf-8")
    assert b"\r\n" not in (ROOT / "space" / "entrypoint.sh").read_bytes()


def make_repo(root: Path) -> None:
    """Minimal fake repo with every path `stage` reads, plus a secret file that must not be staged."""
    for source, _ in sync_space.ROOT_FILES:
        (root / source).parent.mkdir(parents=True, exist_ok=True)
        (root / source).write_text("x", encoding="utf-8")
    for name in sync_space.SPACE_RUNTIME + ["sync_space.py"]:
        (root / "space" / name).write_text("x", encoding="utf-8")
    for package in sync_space.PACKAGES:
        (root / package / "__pycache__").mkdir(parents=True)
        (root / package / "__init__.py").write_text("x", encoding="utf-8")
        (root / package / "__pycache__" / "m.pyc").write_text("x", encoding="utf-8")
    (root / "app" / ".env").write_text("OPENAI_API_KEY=sk-secret", encoding="utf-8")
    (root / "classifier").mkdir()
    for name in sync_space.CLASSIFIER_FILES + ["train.py"]:
        (root / "classifier" / name).write_text("x", encoding="utf-8")
    (root / "data" / "docs").mkdir(parents=True)
    (root / "data" / "docs" / "manifest.csv").write_text("doc_id\n", encoding="utf-8")
    (root / "data" / "graph_dump").mkdir()
    for name in ("neo4j.dump", "manifest.json"):
        (root / "data" / "graph_dump" / name).write_text("x", encoding="utf-8")
    (root / ".env").write_text("OPENAI_API_KEY=sk-secret", encoding="utf-8")


def test_stage_copies_only_what_the_space_needs(tmp_path):
    make_repo(tmp_path / "repo")
    staging = tmp_path / "staging"
    files = {path.relative_to(staging).as_posix() for path in sync_space.stage(staging, root=tmp_path / "repo")}
    assert {"Dockerfile", "README.md", "requirements-space.txt", "space/app.py", "space/entrypoint.sh"} <= files
    assert {"classifier/predict.py", "classifier/data.py", "data/docs/manifest.csv", "graph/.gitkeep"} <= files
    assert "classifier/train.py" not in files and "space/sync_space.py" not in files
    assert not any(".env" in name or "__pycache__" in name for name in files)
    assert "graph/neo4j.dump" not in files
    with_dump = sync_space.stage(staging, include_dump=True, root=tmp_path / "repo")
    assert staging / "graph" / "neo4j.dump" in with_dump


def test_secrets_come_from_env_and_never_from_files(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nOPENAI_API_KEY='sk-file'\nLLM_PROVIDER=openai_compatible\nLLM_MODEL_SMALL=s\n", "utf-8"
    )
    env = sync_space.read_env(env_file, environ={"LLM_MODEL_SMALL": "override"})
    assert env["OPENAI_API_KEY"] == "sk-file" and env["LLM_MODEL_SMALL"] == "override"
    space_secrets, variables = sync_space.space_settings(env)
    assert space_secrets["OPENAI_API_KEY"] == "sk-file" and len(space_secrets["NEO4J_PASSWORD"]) >= 24
    assert "OPENAI_API_KEY" not in variables and variables["LLM_PROVIDER"] == "openai_compatible"
    assert sync_space.space_settings(env)[0]["NEO4J_PASSWORD"] != space_secrets["NEO4J_PASSWORD"]


def test_load_graph_helpers(tmp_path):
    assert not load_graph.is_loaded(tmp_path)
    (tmp_path / "databases" / "neo4j").mkdir(parents=True)
    assert not load_graph.is_loaded(tmp_path)
    (tmp_path / "databases" / "neo4j" / "neostore").write_bytes(b"x")
    assert load_graph.is_loaded(tmp_path)

    local, target = tmp_path / "local", tmp_path / "target"
    local.mkdir()
    target.mkdir()
    (local / "neo4j.dump").write_bytes(b"dump bytes")
    manifest = {"sha256": load_graph.sha256(local / "neo4j.dump"), "neo4j_version": "5.26.32", "counts": {}}
    (local / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    dump, manifest_path = load_graph.fetch(target, local_dir=local)
    load_graph.check(dump, manifest_path)
    dump.write_bytes(b"tampered")
    with pytest.raises(ValueError):
        load_graph.check(dump, manifest_path)


def test_gds_jar_matches_the_neo4j_version():
    feed = [
        {"neo4j": "5.26.31", "jar": "https://gds/2.13.3.jar"},
        {"neo4j": "5.26.32", "jar": "https://gds/2.13.4.jar"},
        {"neo4j": "5.27.0", "jar": "https://gds/2.14.0.jar"},
    ]
    assert install_gds.jar_url(feed, "5.26.32") == "https://gds/2.13.4.jar"
    assert install_gds.jar_url(feed, "5.26.40") == "https://gds/2.13.4.jar"
    with pytest.raises(LookupError):
        install_gds.jar_url(feed, "4.4.0")


def test_dump_manifest(tmp_path):
    dump = tmp_path / "neo4j.dump"
    dump.write_bytes(b"abc")
    path = build_graph_dump.write_manifest(dump, "neo4j:5", "5.26.32", {"nodes": 3, "relationships": 2})
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["neo4j_version"] == "5.26.32" and manifest["size_bytes"] == 3
    assert manifest["sha256"] == load_graph.sha256(dump) and manifest["counts"]["nodes"] == 3
