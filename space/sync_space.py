"""Assemble the Hugging Face Space repo in a staging folder and, with `--upload`, push it with its secrets.

    python -m space.sync_space                    # stage only, into data/space_build (inspect it, `docker build` it)
    python -m space.sync_space --include-dump     # also copy data/graph_dump/neo4j.dump into graph/ (local builds)
    python -m space.sync_space --upload           # stage, upload to Joshssn/football-scout-assistant, set secrets

The Space repo holds only what the container needs: the Dockerfile, README (Space card), requirements, the `space`
runtime scripts, the `app` package (agent, services, LLM client), `rag`, the inference part of `classifier`, the
documents and the RAG index. The graph dump is NOT uploaded with the Space: the image build downloads it from the
dataset repo (`python -m space.build_graph_dump --upload`).

Secrets never touch a file: they are read from `.env` (or the environment) and sent with `HfApi.add_space_secret`.
The Neo4j password is generated at each sync: Neo4j only listens on localhost inside the container, and its
system database (where the password lives) is created at each container start, so a new value is always safe.
"""

import argparse
import os
import secrets
import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPACE_DIR = ROOT / "space"
SPACE_REPO = "Joshssn/football-scout-assistant"
DEFAULT_STAGING = ROOT / "data" / "space_build"  # under data/: git-ignored
DUMP_DIR = ROOT / "data" / "graph_dump"

# (source relative to the repo root, destination in the Space repo)
ROOT_FILES = [
    ("space/Dockerfile", "Dockerfile"),
    ("space/README.md", "README.md"),
    ("space/requirements-space.txt", "requirements-space.txt"),
]
SPACE_RUNTIME = ["__init__.py", "app.py", "entrypoint.sh", "install_gds.py", "load_graph.py", "warmup.py"]
CLASSIFIER_FILES = ["__init__.py", "data.py", "predict.py"]
PACKAGES = ["app", "rag"]
DATA_DIRS = ["data/docs", "data/rag_index"]
IGNORED = shutil.ignore_patterns(  # pylint: disable=invalid-name
    "__pycache__", "*.pyc", ".pytest_cache", ".DS_Store", ".env", ".env.*"
)
# Remote folders fully owned by this script: files that disappeared locally are deleted from the Space too.
OWNED_REMOTE = ["app/**", "rag/**", "classifier/**", "space/**", "data/**", "graph/**"]

SECRET_KEYS = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY"]
VARIABLE_KEYS = ["LLM_PROVIDER", "LLM_MODEL_SMALL", "LLM_MODEL_LARGE", "LLM_BASE_URL", "HEADLINE_MODEL"]


def log(message: str) -> None:
    """Print one progress line."""
    print(f"[space] {message}", flush=True)


def stage(staging: Path = DEFAULT_STAGING, include_dump: bool = False, root: Path = ROOT) -> list[Path]:
    """Rebuild `staging` from scratch with the Space repo contents; return the staged files (sorted)."""
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for source, destination in ROOT_FILES:
        shutil.copy2(root / source, staging / destination)
    (staging / "space").mkdir()
    for name in SPACE_RUNTIME:
        shutil.copy2(root / "space" / name, staging / "space" / name)
    for package in PACKAGES:
        shutil.copytree(root / package, staging / package, ignore=IGNORED)
    (staging / "classifier").mkdir()
    for name in CLASSIFIER_FILES:
        shutil.copy2(root / "classifier" / name, staging / "classifier" / name)
    for folder in DATA_DIRS:
        if (root / folder).is_dir():
            shutil.copytree(root / folder, staging / folder, ignore=IGNORED)
        else:
            log(f"WARNING: {folder} is missing; the image build will rebuild what it can")
    graph = staging / "graph"
    graph.mkdir()
    (graph / ".gitkeep").write_text("", encoding="utf-8")
    if include_dump:
        for name in ("neo4j.dump", "manifest.json"):
            shutil.copy2(root / "data" / "graph_dump" / name, graph / name)
    return sorted(path for path in staging.rglob("*") if path.is_file())


def read_env(path: Path = ROOT / ".env", environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Settings from `.env`, overridden by the process environment (values are never printed)."""
    values: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip().removeprefix("export ").strip()] = value.strip().strip("'\"")
    environ = os.environ if environ is None else environ
    for key in [*SECRET_KEYS, *VARIABLE_KEYS, "HF_TOKEN"]:
        if environ.get(key):
            values[key] = environ[key]
    return values


def space_settings(env: Mapping[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """(secrets, variables) to set on the Space: API keys and a fresh Neo4j password are secrets."""
    space_secrets = {key: env[key] for key in SECRET_KEYS if env.get(key)}
    space_secrets["NEO4J_PASSWORD"] = secrets.token_urlsafe(24)
    variables = {key: env[key] for key in VARIABLE_KEYS if env.get(key)}
    if variables.get("LLM_PROVIDER") == "fake":
        log("WARNING: LLM_PROVIDER=fake: the public Space would answer with the scripted test model")
    return space_secrets, variables


def upload(staging: Path, repo_id: str, env: Mapping[str, str], private: bool = False) -> str:
    """Create the Docker Space if needed, set its secrets and variables, then upload the staging folder."""
    from huggingface_hub import HfApi  # pylint: disable=import-outside-toplevel  # only the upload needs it

    api = HfApi(token=env.get("HF_TOKEN") or None)
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", private=private, exist_ok=True)
    space_secrets, variables = space_settings(env)
    for key, value in space_secrets.items():
        api.add_space_secret(repo_id, key, value)
    for key, value in variables.items():
        api.add_space_variable(repo_id, key, value)
    log(f"secrets set: {sorted(space_secrets)}; variables set: {sorted(variables)}")
    commit = api.upload_folder(
        repo_id=repo_id,
        repo_type="space",
        folder_path=staging,
        commit_message="Deploy the Football Scout Assistant",
        delete_patterns=OWNED_REMOTE,
    )
    log(f"uploaded: {commit}")
    return f"https://huggingface.co/spaces/{repo_id}"


def summarise(files: Iterable[Path], staging: Path) -> str:
    """Short description of the staged tree: file count and size per top-level entry."""
    sizes: dict[str, tuple[int, int]] = {}
    for path in files:
        top = path.relative_to(staging).parts[0]
        count, size = sizes.get(top, (0, 0))
        sizes[top] = (count + 1, size + path.stat().st_size)
    return ", ".join(f"{top} ({count} files, {size / 1e6:.1f} MB)" for top, (count, size) in sorted(sizes.items()))


def main(argv: list[str] | None = None) -> None:
    """Stage, and upload when asked."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--staging", type=Path, default=DEFAULT_STAGING, help="staging folder (recreated)")
    parser.add_argument("--include-dump", action="store_true", help="copy the local graph dump into graph/")
    parser.add_argument("--upload", action="store_true", help=f"upload to the Space {SPACE_REPO}")
    parser.add_argument("--repo-id", default=SPACE_REPO, help="Space repo id")
    parser.add_argument("--private", action="store_true", help="create the Space private (first upload only)")
    args = parser.parse_args(argv)
    if args.upload and args.include_dump:
        parser.error("--include-dump is for local builds: the Space downloads the dump from the dataset repo")
    files = stage(args.staging, include_dump=args.include_dump)
    log(f"staged {len(files)} files in {args.staging}: {summarise(files, args.staging)}")
    if args.upload:
        log(upload(args.staging, args.repo_id, read_env(), private=args.private))


if __name__ == "__main__":
    main()
