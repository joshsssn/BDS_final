"""Download the Neo4j Graph Data Science plugin matching a Neo4j version into the plugins folder (image build).

The agent's `similar_players` tool calls `gds.similarity.cosine` at query time, so the Space needs the plugin even
though every GDS score (PageRank, betweenness, Louvain, FastRP) is precomputed in the graph dump. The jar is looked up
in the official versions feed, as the Neo4j image itself does for `NEO4J_PLUGINS`.

Usage: `python space/install_gds.py 5.26.32 /var/lib/neo4j/plugins`
"""

import json
import sys
import urllib.request
from pathlib import Path

VERSIONS_FEED = "https://graphdatascience.ninja/versions.json"


def jar_url(feed: list[dict], neo4j_version: str) -> str:
    """URL of the GDS jar built for `neo4j_version` (exact match first, then the same minor version)."""
    exact = [entry["jar"] for entry in feed if entry.get("neo4j") == neo4j_version]
    if exact:
        return exact[-1]
    minor = ".".join(neo4j_version.split(".")[:2])
    same_minor = [entry["jar"] for entry in feed if str(entry.get("neo4j", "")).startswith(minor + ".")]
    if not same_minor:
        raise LookupError(f"no GDS release listed for Neo4j {neo4j_version}")
    return same_minor[-1]


def main(neo4j_version: str, plugins_dir: str) -> None:
    """Resolve and download the jar."""
    with urllib.request.urlopen(VERSIONS_FEED, timeout=60) as response:
        feed = json.load(response)
    url = jar_url(feed, neo4j_version)
    target = Path(plugins_dir) / "graph-data-science.jar"
    print(f"[gds] {url} -> {target}", flush=True)
    urllib.request.urlretrieve(url, target)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
