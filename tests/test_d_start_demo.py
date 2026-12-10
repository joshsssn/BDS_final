"""Tests of the one-command demo launcher, without Docker, Neo4j or network."""

import pytest

from scripts import start_demo
from scripts.start_demo import MINI, REAL, docker_run_args, parse_args, target_env


def test_real_target_keeps_its_data_in_a_volume_and_never_uses_the_test_ports():
    args = docker_run_args(REAL)
    assert ["-v", "scout-neo4j-demo-data:/data"] == args[args.index("-v"): args.index("-v") + 2]
    assert "--rm" not in args and "7690:7687" in args
    assert 'NEO4J_PLUGINS=["graph-data-science"]' in args
    assert {REAL.port, MINI.port}.isdisjoint({7687, 7688, 7689})


def test_mini_target_is_disposable():
    args = docker_run_args(MINI)
    assert "--rm" in args and "-v" not in args and "7691:7687" in args


def test_environment_overrides_neo4j_only(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "from-env")
    env = target_env(REAL)
    assert env["NEO4J_URI"] == "bolt://localhost:7690" and env["NEO4J_PASSWORD"] == "demopassword"
    assert env["LLM_PROVIDER"] == "from-env"
    assert target_env(MINI)["NEO4J_URI"] == "bolt://localhost:7691"


def test_options():
    args = parse_args(["--mini", "--no-browser"])
    assert args.mini and args.no_browser and not args.import_rumours and not args.stop
    assert not parse_args([]).mini


def test_a_clear_message_when_docker_is_missing(monkeypatch):
    monkeypatch.setattr(start_demo.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="Docker is not running"):
        start_demo.main(["--no-browser"])
