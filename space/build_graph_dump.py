"""Produce a native Neo4j dump of the real demo graph, and optionally upload it to a Hugging Face dataset repo.

Run with `python -m space.build_graph_dump [--upload]` once `python -m scripts.start_demo` has loaded the real graph
(container `scout-neo4j-demo`, volume `scout-neo4j-demo-data`).

Why a dump, and why this way
----------------------------
The Space must start fast and reliably, so it loads a ready-made store instead of re-running the ingestion (several
minutes and a 1 GB DuckDB download). `neo4j-admin database dump` gives an exact copy of the store, its indexes
(including the full-text indexes used to resolve names) and its constraints, in one compressed file that
`neo4j-admin database load` restores in seconds. Neo4j Community can only dump an *offline* database, and the demo
container must keep running, so the script never touches it:

1. The demo volume is copied, read-only, into a temporary volume while the server is idle. (Neo4j Community has no
   `db.checkpoint()` procedure; it is tried first and skipped when absent. The copy holds the transaction logs, so
   recovery replays whatever the store files had not flushed yet.)
2. A temporary container starts Neo4j on the copy (it runs recovery from the transaction logs if needed), the node
   and relationship counts are compared with the live server, and the container is stopped cleanly.
3. `neo4j-admin database dump` runs on the clean, offline copy, with the same Neo4j version as the demo.
4. A manifest (Neo4j version, counts, size, sha256) is written next to the dump; `--upload` pushes both, plus a
   dataset card, to `Joshssn/football-scout-graph`.

Alternatives considered: an APOC or Cypher export keeps the server online too, but it has to rebuild every index and
constraint and re-type every property (dates, float arrays of the embeddings) on import, which is slower and easier
to get subtly wrong; dumping the live volume directly is refused by Neo4j (store lock) or gives a torn copy.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO_CONTAINER = "scout-neo4j-demo"
DEMO_VOLUME = "scout-neo4j-demo-data"
DEMO_PASSWORD = "demopassword"  # the password `scripts.start_demo` gives the real demo graph
COPY_VOLUME = "scout-graph-dump-copy"
TEMP_CONTAINER = "scout-graph-dump-tmp"
DATASET_REPO = "Joshssn/football-scout-graph"
DUMP_NAME = "neo4j.dump"
MANIFEST_NAME = "manifest.json"
START_TIMEOUT_S = 240

COUNT_QUERIES = {
    "nodes": "MATCH (n) RETURN count(n) AS value",
    "relationships": "MATCH ()-[r]->() RETURN count(r) AS value",
}

DATASET_CARD = """---
license: cc0-1.0
pretty_name: Football Scout Assistant - Neo4j transfer graph dump
tags:
- neo4j
- football
- knowledge-graph
---

# Football Scout Assistant: Neo4j graph dump

A `neo4j-admin database dump` of the transfer knowledge graph used by the
[Football Scout Assistant](https://huggingface.co/spaces/Joshssn/football-scout-assistant) Space: players, clubs,
competitions, transfers, market valuations and teammate links of 7 European leagues since 2015, built from the CC0
[transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets), plus the GDS scores (PageRank,
betweenness, Louvain communities, FastRP embeddings) and the link-prediction results computed offline.

`manifest.json` gives the Neo4j version the dump was made with (load it with the same 5.x version), the node and
relationship counts and the sha256 of the file.

```bash
neo4j-admin database load neo4j --from-path=<folder containing neo4j.dump> --overwrite-destination=true
```
"""


def log(message: str) -> None:
    """Print one progress line."""
    print(f"[dump] {message}", flush=True)


def docker(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run a docker command and return its result (no shell, no path conversion)."""
    env = {**os.environ, "MSYS_NO_PATHCONV": "1"}
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check, env=env)


def cypher(container: str, query: str, password: str | None) -> str:
    """Run one Cypher query with cypher-shell inside a container and return its plain output."""
    auth = ["-u", "neo4j", "-p", password] if password else []
    result = docker("exec", container, "cypher-shell", *auth, "--format", "plain", query)
    return result.stdout.strip()


def count(container: str, query: str, password: str | None) -> int:
    """Run a `RETURN ... AS value` query and parse the single integer it returns."""
    return int(cypher(container, query, password).splitlines()[-1])


def counts(container: str, password: str | None) -> dict[str, int]:
    """Node and relationship counts of a running server."""
    return {name: count(container, query, password) for name, query in COUNT_QUERIES.items()}


def wait_for_bolt(container: str, password: str | None, timeout_s: float = START_TIMEOUT_S) -> None:
    """Block until the container's Neo4j answers a query, or fail after `timeout_s`."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            cypher(container, "RETURN 1", password)
            return
        except subprocess.CalledProcessError:
            time.sleep(3)
    logs = docker("logs", "--tail", "30", container, check=False).stdout
    raise RuntimeError(f"{container} did not answer within {timeout_s:.0f} s:\n{logs}")


def demo_image(container: str) -> tuple[str, str]:
    """Image and Neo4j version of the running demo container (the dump must be made with the same version)."""
    state = docker("inspect", "-f", "{{.State.Running}} {{.Config.Image}}", container, check=False)
    if state.returncode != 0 or not state.stdout.startswith("true"):
        raise SystemExit(f"{container} is not running: start it with `python -m scripts.start_demo` first.")
    image = state.stdout.split()[1]
    version = docker("exec", container, "neo4j", "--version").stdout.strip()
    return image, version


def remove_temporaries() -> None:
    """Remove the temporary container and volume of a previous or current run (never the demo ones)."""
    docker("rm", "-f", TEMP_CONTAINER, check=False)
    docker("volume", "rm", "-f", COPY_VOLUME, check=False)


def copy_volume(image: str) -> None:
    """Copy the demo volume, mounted read-only, into a fresh temporary volume."""
    docker("volume", "create", COPY_VOLUME)
    docker(
        "run", "--rm", "--entrypoint", "cp",
        "-v", f"{DEMO_VOLUME}:/from:ro", "-v", f"{COPY_VOLUME}:/to",
        image, "-a", "/from/.", "/to/",
    )  # fmt: skip


def recover_copy(image: str, expected: dict[str, int]) -> None:
    """Start Neo4j on the copy (recovery), check its counts against the live graph, then stop it cleanly."""
    docker(
        "run", "-d", "--name", TEMP_CONTAINER, "-v", f"{COPY_VOLUME}:/data",
        "-e", "NEO4J_AUTH=none", "-e", "NEO4J_server_memory_heap_max__size=1G",
        "-e", "NEO4J_server_memory_pagecache_size=512M", image,
    )  # fmt: skip
    try:
        wait_for_bolt(TEMP_CONTAINER, None)
        found = counts(TEMP_CONTAINER, None)
        if found != expected:
            raise RuntimeError(f"the copy differs from the live graph: {found} != {expected}")
        log(f"copy recovered and checked: {found}")
    finally:
        docker("stop", "-t", "120", TEMP_CONTAINER, check=False)
        docker("rm", "-f", TEMP_CONTAINER, check=False)


def dump_copy(image: str, out_dir: Path) -> Path:
    """Dump the offline copy into `out_dir` with neo4j-admin and return the dump path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / DUMP_NAME
    target.unlink(missing_ok=True)
    docker(
        "run", "--rm", "--entrypoint", "neo4j-admin",
        "-v", f"{COPY_VOLUME}:/data", "-v", f"{out_dir.resolve()}:/dumps", image,
        "database", "dump", "neo4j", "--to-path=/dumps", "--overwrite-destination=true",
    )  # fmt: skip
    if not target.is_file():
        raise RuntimeError(f"neo4j-admin did not write {target}")
    return target


def sha256(path: Path) -> str:
    """Hex sha256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(dump: Path, image: str, version: str, graph_counts: dict[str, int]) -> Path:
    """Write the manifest that the Space checks before loading the dump."""
    manifest = {
        "file": dump.name,
        "neo4j_version": version.split()[-1],
        "image": image,
        "counts": graph_counts,
        "size_bytes": dump.stat().st_size,
        "sha256": sha256(dump),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path = dump.parent / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def upload(dump: Path, manifest: Path, repo_id: str) -> None:
    """Create the public dataset repo if needed and upload the dump, its manifest and the dataset card."""
    from huggingface_hub import HfApi  # pylint: disable=import-outside-toplevel  # only the upload needs it

    api = HfApi(token=os.getenv("HF_TOKEN") or None)
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    api.upload_file(
        path_or_fileobj=DATASET_CARD.encode(), path_in_repo="README.md", repo_id=repo_id, repo_type="dataset"
    )
    api.upload_file(path_or_fileobj=str(manifest), path_in_repo=MANIFEST_NAME, repo_id=repo_id, repo_type="dataset")
    api.upload_file(path_or_fileobj=str(dump), path_in_repo=DUMP_NAME, repo_id=repo_id, repo_type="dataset")
    log(f"uploaded to https://huggingface.co/datasets/{repo_id}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "graph_dump", help="where to write the dump")
    parser.add_argument("--password", default=DEMO_PASSWORD, help="password of the running demo graph")
    parser.add_argument("--upload", action="store_true", help=f"upload the dump to the dataset repo {DATASET_REPO}")
    parser.add_argument("--repo-id", default=DATASET_REPO, help="dataset repo to upload to")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Copy, recover, check, dump and optionally upload."""
    args = parse_args(argv)
    image, version = demo_image(DEMO_CONTAINER)
    log(f"demo container runs {image} ({version})")
    try:
        cypher(DEMO_CONTAINER, "CALL db.checkpoint()", args.password)
    except subprocess.CalledProcessError:
        log("no db.checkpoint() on this edition: recovery of the copy will replay the transaction logs")
    expected = counts(DEMO_CONTAINER, args.password)
    log(f"live graph: {expected}")
    remove_temporaries()
    try:
        copy_volume(image)
        log("volume copied")
        recover_copy(image, expected)
        dump = dump_copy(image, args.out_dir)
    finally:
        remove_temporaries()
    manifest = write_manifest(dump, image, version, expected)
    log(f"dump written: {dump} ({dump.stat().st_size / 1e6:.1f} MB), manifest: {manifest}")
    if args.upload:
        upload(dump, manifest, args.repo_id)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(f"docker failed: {' '.join(error.cmd)}\n{error.stderr}")
