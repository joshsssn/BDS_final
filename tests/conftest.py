"""Shared pytest fixtures.

- `neo4j_db`: client bound to the test Neo4j (`make test-db`), wiped and loaded with the mini graph once
  per session. Tests using it are skipped when the test database is unreachable.
"""

import os
from pathlib import Path

import pytest

from app.config import get_settings
from app.database.neo4j import Neo4jClient
from scripts.cypher_files import run_file

ROOT = Path(__file__).resolve().parents[1]
CONSTRAINTS = ROOT / "scripts" / "constraints.cypher"
FIXTURES = ROOT / "tests" / "fixtures"


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch):
    """Tests never call a paid LLM, whatever `.env` says."""
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(scope="session")
def neo4j_db():
    """Test database loaded with constraints, mini_graph.cypher, then any other fixtures/*.cypher."""
    uri = os.getenv("NEO4J_TEST_URI", "bolt://localhost:7688")
    password = os.getenv("NEO4J_TEST_PASSWORD", "testpassword")
    client = Neo4jClient(uri, ("neo4j", password))
    if not client.ping():
        client.close()
        pytest.skip("test Neo4j unreachable: start it with `make test-db`")
    client.write("MATCH (n) DETACH DELETE n")
    run_file(client, CONSTRAINTS)
    run_file(client, FIXTURES / "mini_graph.cypher")
    for extra in sorted(FIXTURES.glob("*.cypher")):
        if extra.name != "mini_graph.cypher":
            run_file(client, extra)
    yield client
    client.close()

