# Hugging Face Space (Docker SDK) of the Football Scout Assistant: Neo4j 5 + GDS and the Gradio app in one container.
#
# Build context = the staging folder assembled by `space/sync_space.py` (this file sits at its root as `Dockerfile`).
# The graph is loaded at BUILD time from the dump (graph/neo4j.dump in the context, else the public dataset
# Joshssn/football-scout-graph), and the models are downloaded at build time too: a cold start only boots Neo4j
# (~20 s) and the app. Runs as uid 1000 and serves port 7860 only, as Spaces require.

# Same Neo4j version as the store the dump was made from (see graph manifest.json).
ARG NEO4J_IMAGE=neo4j:5.26.32-community
FROM ${NEO4J_IMAGE}

ARG NEO4J_VERSION=5.26.32
# Bump to force a fresh download of the graph dump from the dataset repo.
ARG GRAPH_DATASET_REVISION=main

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/var/lib/neo4j/bin:$PATH \
    NEO4J_HOME=/var/lib/neo4j \
    NEO4J_ROOT=/srv/neo4j \
    NEO4J_CONF=/srv/neo4j/conf \
    NEO4J_URI=bolt://127.0.0.1:7687 \
    NEO4J_USER=neo4j \
    NEO4J_DATABASE=neo4j \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False \
    GRAPH_DATASET_REVISION=${GRAPH_DATASET_REVISION}

# Python (Debian's 3.13, the version the project is developed with) and the user Spaces run as (uid 1000).
# The Neo4j distribution is made readable by that user; its data, logs and config live under /srv/neo4j.
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv \
    && useradd --create-home --uid 1000 --shell /bin/bash user \
    && mkdir -p /srv/neo4j /home/user/app \
    && chown -R 1000:1000 /var/lib/neo4j /srv/neo4j /home/user /opt/venv

USER 1000
WORKDIR /home/user/app

COPY --chown=1000:1000 requirements-space.txt ./
RUN pip install -r requirements-space.txt

# GDS plugin: the agent's `similar_players` tool calls gds.similarity.cosine at query time.
COPY --chown=1000:1000 space/install_gds.py ./space/
RUN python space/install_gds.py "${NEO4J_VERSION}" /var/lib/neo4j/plugins

# The graph: write neo4j.conf and load the dump into /srv/neo4j/data (offline, neo4j-admin).
COPY --chown=1000:1000 space/__init__.py space/load_graph.py space/entrypoint.sh ./space/
COPY --chown=1000:1000 graph/ ./graph/
RUN bash space/entrypoint.sh prepare \
    && python -c "from space.load_graph import is_loaded; assert is_loaded(), 'graph not loaded'" \
    && rm -rf ./graph

# Application code, documents and RAG index, then the models into the image cache.
COPY --chown=1000:1000 app/ ./app/
COPY --chown=1000:1000 rag/ ./rag/
COPY --chown=1000:1000 classifier/ ./classifier/
COPY --chown=1000:1000 data/ ./data/
COPY --chown=1000:1000 space/ ./space/
RUN python -m space.warmup

EXPOSE 7860
ENTRYPOINT ["tini", "-g", "--"]
CMD ["bash", "space/entrypoint.sh"]
