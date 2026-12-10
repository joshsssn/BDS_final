"""Prepare the graph in one command: Neo4j with the real data, GDS scores and link predictions.

Run with `python -m scripts.start_demo` (Windows: `.venv\\Scripts\\python -m scripts.start_demo`).

1. Neo4j 5 + GDS in Docker, container `scout-neo4j-demo` on port 7690, with a named volume: the graph survives a
   restart, so only the first start loads the data (about 3 minutes). It never touches the test database (7688).
2. The Transfermarkt DuckDB file is downloaded if `data/` does not have it (same URL as `make data`).
3. Empty graph: ingestion (`scripts.seed_data`). No predictions yet: training of the link-prediction model
   (`ml.train_link_prediction`). Every start: GDS refresh (a few seconds; the scores are recomputed).
4. The command exits once the graph is ready; Neo4j keeps running (bolt://localhost:7690) until `--stop`.

`--mini` serves the fictitious mini graph of the tests instead (container `scout-neo4j-mini`, port 7691, reloaded at
every start): no download, ready in about 30 seconds.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DUCKDB_URL = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/transfermarkt-datasets.duckdb"
NEO4J_IMAGE = "neo4j:5"
START_TIMEOUT_S = 180


@dataclass(frozen=True)
class Target:
    """One Neo4j container the demo can run on."""

    container: str
    port: int
    password: str
    volume: str | None


REAL = Target("scout-neo4j-demo", 7690, "demopassword", "scout-neo4j-demo-data")
MINI = Target("scout-neo4j-mini", 7691, "minipassword", None)


def log(message: str) -> None:
    """Print one progress line."""
    print(f"[demo] {message}", flush=True)


def docker(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run a docker command and return its result."""
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check)


def docker_run_args(target: Target) -> list[str]:
    """Arguments of `docker run` for a target (GDS enabled, heap sized for the real graph)."""
    args = ["run", "-d", "--name", target.container, "-p", f"{target.port}:7687"]
    if target.volume:
        args += ["-v", f"{target.volume}:/data"]
    else:
        args.append("--rm")
    return args + [
        "-e",
        f"NEO4J_AUTH=neo4j/{target.password}",
        "-e",
        'NEO4J_PLUGINS=["graph-data-science"]',
        "-e",
        "NEO4J_dbms_security_procedures_unrestricted=gds.*",
        "-e",
        "NEO4J_server_memory_heap_max__size=2G",
        "-e",
        "NEO4J_server_memory_pagecache_size=1G",
        NEO4J_IMAGE,
    ]


def container_state(name: str) -> str:
    """`running`, `exited`, ... or `missing` when the container does not exist."""
    result = docker("inspect", "-f", "{{.State.Status}}", name, check=False)
    return result.stdout.strip() if result.returncode == 0 else "missing"


def ensure_container(target: Target) -> None:
    """Start the container of the target, creating it if needed."""
    state = container_state(target.container)
    if state == "running":
        log(f"{target.container} is already running (bolt://localhost:{target.port})")
    elif state == "missing":
        log(f"creating {target.container} on port {target.port}")
        docker(*docker_run_args(target))
    else:
        log(f"restarting {target.container}")
        docker("start", target.container)


def target_env(target: Target) -> dict[str, str]:
    """Environment of the child processes: it overrides `.env` for Neo4j only."""
    env = dict(os.environ)
    env.update(NEO4J_URI=f"bolt://localhost:{target.port}", NEO4J_USER="neo4j", NEO4J_PASSWORD=target.password)
    return env


def connect(target: Target):
    """Client on the target, once it answers (Neo4j takes 20 to 60 s to start)."""
    from app.database.neo4j import Neo4jClient  # pylint: disable=import-outside-toplevel

    deadline = time.monotonic() + START_TIMEOUT_S
    while True:
        client = Neo4jClient(f"bolt://localhost:{target.port}", ("neo4j", target.password))
        if client.ping():
            return client
        client.close()
        if time.monotonic() > deadline:
            raise SystemExit(f"Neo4j did not answer on port {target.port} within {START_TIMEOUT_S} s")
        time.sleep(2)


def count(client, query: str) -> int:
    """First column of the first row of a counting query."""
    rows = client.read(query)
    return int(rows[0]["n"]) if rows else 0


def run_module(module: str, env: dict[str, str], *args: str) -> None:
    """Run `python -m <module>` with the demo environment; stop the demo if it fails."""
    log(f"running {module} {' '.join(args)}".rstrip())
    if subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT, env=env, check=False).returncode:
        raise SystemExit(f"{module} failed: see the output above")


def download_duckdb(path: Path) -> None:
    """Download the Transfermarkt DuckDB file if it is missing."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    log(f"downloading the Transfermarkt DuckDB file to {path} (about 200 MB)")
    partial = path.with_suffix(".part")
    with urllib.request.urlopen(DUCKDB_URL, timeout=60) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out, length=1 << 20)
    partial.replace(path)


def prepare_real(client, env: dict[str, str]) -> None:
    """Load the real graph and the predictions when they are missing."""
    if count(client, "MATCH (p:Player) RETURN count(p) AS n") == 0:
        download_duckdb(ROOT / env.get("DUCKDB_PATH", "data/transfermarkt-datasets.duckdb"))
        log("empty graph: loading the real data (about 3 minutes, only the first time)")
        run_module("scripts.seed_data", env)
    if count(client, "MATCH ()-[r:PREDICTED_LINK]->() RETURN count(r) AS n") == 0:
        log("no predictions yet: training the link-prediction model (about 30 s)")
        run_module("ml.train_link_prediction", env)


def prepare_mini(client) -> None:
    """Reload the mini graph of the tests (constraints, then every fixture file)."""
    from scripts.cypher_files import run_file  # pylint: disable=import-outside-toplevel

    fixtures = ROOT / "tests" / "fixtures"
    log("loading the mini graph of the tests")
    client.write("MATCH (n) DETACH DELETE n")
    run_file(client, ROOT / "scripts" / "constraints.cypher")
    run_file(client, fixtures / "mini_graph.cypher")
    for extra in sorted(fixtures.glob("*.cypher")):
        if extra.name != "mini_graph.cypher":
            run_file(client, extra)


def refresh_gds(client) -> None:
    """Recompute the network scores (PageRank, Louvain, betweenness, FastRP)."""
    from app.services.gds import GdsService  # pylint: disable=import-outside-toplevel

    report = GdsService(client).refresh()
    log(f"GDS scores computed in {report.duration_s:.1f} s")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description="Prepare the graph: Neo4j with the real data, GDS, predictions.")
    parser.add_argument("--mini", action="store_true", help="serve the fictitious mini graph of the tests")
    parser.add_argument(
        "--import-rumours", action="store_true", help="import press rumours first (spends a little LLM credit)"
    )
    parser.add_argument("--no-browser", action="store_true", help="kept for compatibility: no browser is opened")
    parser.add_argument("--stop", action="store_true", help="stop the demo Neo4j containers and exit")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Entry point of the demo."""
    args = parse_args(argv)
    if shutil.which("docker") is None or docker("info", check=False).returncode:
        raise SystemExit("Docker is not running: start Docker Desktop, then run this command again")
    if args.stop:
        for target in (REAL, MINI):
            if container_state(target.container) == "running":
                docker("stop", target.container)
                log(f"{target.container} stopped")
        return
    target = MINI if args.mini else REAL
    env = target_env(target)
    ensure_container(target)
    client = connect(target)
    try:
        if args.mini:
            prepare_mini(client)
        else:
            prepare_real(client, env)
            if args.import_rumours:
                run_module("scripts.import_articles", env)
        refresh_gds(client)
        players = count(client, "MATCH (p:Player) RETURN count(p) AS n")
        log(f"graph ready: {players:,} players")
    finally:
        client.close()
    log(f"Neo4j ready: bolt://localhost:{target.port} (neo4j / {target.password}); `--stop` stops it")


if __name__ == "__main__":
    main()
