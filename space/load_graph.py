"""Load the Neo4j dump of the transfer graph into the Space's Neo4j store (offline, with neo4j-admin).

Used twice in the Space image: at build time (`python -m space.load_graph`), so that a container starts with the
graph already in place, and by `entrypoint.sh` at start-up if the build could not fetch the dump. The dump comes
from `graph/neo4j.dump` in the build context when present (local builds), otherwise from the public dataset repo
`Joshssn/football-scout-graph` (see `space/build_graph_dump.py`). Its sha256 is checked against the manifest
before loading.

Exit code 0 when the graph is loaded (or already there), 1 otherwise: the caller decides whether that is fatal.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DATASET_REPO = os.getenv("GRAPH_DATASET_REPO", "Joshssn/football-scout-graph")
DATASET_REVISION = os.getenv("GRAPH_DATASET_REVISION", "main")
DUMP_NAME = "neo4j.dump"
MANIFEST_NAME = "manifest.json"
DATA_DIR = Path(os.getenv("NEO4J_DATA_DIR", "/srv/neo4j/data"))
LOCAL_DUMP_DIR = Path(__file__).resolve().parents[1] / "graph"


def log(message: str) -> None:
    """Print one progress line."""
    print(f"[graph] {message}", flush=True)


def is_loaded(data_dir: Path = DATA_DIR) -> bool:
    """True when the `neo4j` database already has a store in `data_dir`."""
    store = data_dir / "databases" / "neo4j"
    return store.is_dir() and any(store.iterdir())


def sha256(path: Path) -> str:
    """Hex sha256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check(dump: Path, manifest: Path | None) -> None:
    """Raise when the manifest exists and the dump does not match its sha256."""
    if manifest is None or not manifest.is_file():
        log("no manifest next to the dump: integrity not checked")
        return
    expected = json.loads(manifest.read_text(encoding="utf-8"))
    if sha256(dump) != expected.get("sha256"):
        raise ValueError(f"{dump} does not match the sha256 of {manifest}")
    log(f"dump checked: Neo4j {expected.get('neo4j_version')}, {expected.get('counts')}")


def fetch(target_dir: Path, local_dir: Path = LOCAL_DUMP_DIR) -> tuple[Path, Path | None]:
    """Put the dump (and its manifest if any) in `target_dir`, from the build context or the dataset repo."""
    local = local_dir / DUMP_NAME
    if local.is_file():
        log(f"using the dump of the build context ({local.stat().st_size / 1e6:.1f} MB)")
        shutil.copy2(local, target_dir / DUMP_NAME)
        manifest = local_dir / MANIFEST_NAME
        if manifest.is_file():
            shutil.copy2(manifest, target_dir / MANIFEST_NAME)
    else:
        from huggingface_hub import hf_hub_download  # pylint: disable=import-outside-toplevel

        log(f"downloading the dump from the dataset {DATASET_REPO}@{DATASET_REVISION}")
        for name in (MANIFEST_NAME, DUMP_NAME):
            hf_hub_download(DATASET_REPO, name, repo_type="dataset", revision=DATASET_REVISION, local_dir=target_dir)
    manifest_path = target_dir / MANIFEST_NAME
    return target_dir / DUMP_NAME, manifest_path if manifest_path.is_file() else None


def load(dump_dir: Path) -> None:
    """Run `neo4j-admin database load` on the folder that holds `neo4j.dump` (Neo4j must be stopped)."""
    command = ["neo4j-admin", "database", "load", "neo4j", f"--from-path={dump_dir}", "--overwrite-destination=true"]
    subprocess.run(command, check=True)


def main(argv: list[str] | None = None) -> int:
    """Fetch, check and load the dump unless the store already exists."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="reload even if a store already exists")
    args = parser.parse_args(argv)
    if is_loaded() and not args.force:
        log("graph already loaded")
        return 0
    try:
        with tempfile.TemporaryDirectory(prefix="graph-dump-") as tmp:
            dump, manifest = fetch(Path(tmp))
            check(dump, manifest)
            load(dump.parent)
    except Exception as error:  # pylint: disable=broad-exception-caught  # reported, the caller decides
        log(f"could not load the graph: {type(error).__name__}: {error}")
        return 1
    log("graph loaded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
