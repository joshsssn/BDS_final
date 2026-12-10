#!/usr/bin/env bash
# Start-up of the Football Scout Assistant Space: Neo4j 5 (local only) + the Gradio app on port 7860.
#
# 1. Write neo4j.conf from the environment (memory, read-only mode), bolt bound to 127.0.0.1 only.
# 2. Load the graph dump if the image does not already hold it (normally done at build time).
# 3. Set the Neo4j password: NEO4J_PASSWORD (Space secret) or a random one generated here, never stored.
# 4. Start Neo4j, wait for bolt, then start the app. If either process exits, the container exits, so that the
#    Space restarts it instead of serving a half-broken app.
#
# `entrypoint.sh prepare` only runs steps 1-2 and exits: the Dockerfile calls it to bake the graph into the image.
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NEO4J_ROOT="${NEO4J_ROOT:-/srv/neo4j}"
export NEO4J_CONF="${NEO4J_ROOT}/conf"
export NEO4J_DATA_DIR="${NEO4J_ROOT}/data"
BOLT_TIMEOUT_S="${BOLT_TIMEOUT_S:-180}"

log() { echo "[entrypoint] $*"; }

write_conf() {
  mkdir -p "${NEO4J_CONF}" "${NEO4J_ROOT}/logs" "${NEO4J_ROOT}/run" "${NEO4J_DATA_DIR}"
  cat > "${NEO4J_CONF}/neo4j.conf" <<EOF
server.default_listen_address=127.0.0.1
server.bolt.enabled=true
server.bolt.listen_address=127.0.0.1:7687
server.http.enabled=false
server.https.enabled=false
server.directories.data=${NEO4J_DATA_DIR}
server.directories.logs=${NEO4J_ROOT}/logs
server.directories.run=${NEO4J_ROOT}/run
server.directories.import=${NEO4J_ROOT}/import
server.directories.plugins=/var/lib/neo4j/plugins
server.memory.heap.initial_size=${NEO4J_HEAP:-2g}
server.memory.heap.max_size=${NEO4J_HEAP:-2g}
server.memory.pagecache.size=${NEO4J_PAGECACHE:-1g}
server.databases.default_to_read_only=${NEO4J_READ_ONLY:-true}
db.tx_log.rotation.retention_policy=1 files
dbms.security.auth_enabled=true
dbms.security.procedures.unrestricted=gds.*
dbms.usage_report.enabled=false
server.jvm.additional=-XX:+UseG1GC
server.jvm.additional=-XX:+ExitOnOutOfMemoryError
server.jvm.additional=--add-opens=java.base/java.nio=ALL-UNNAMED
server.jvm.additional=--add-opens=java.base/java.io=ALL-UNNAMED
server.jvm.additional=--add-opens=java.base/sun.nio.ch=ALL-UNNAMED
server.jvm.additional=--enable-native-access=ALL-UNNAMED
EOF
}

wait_for_bolt() {
  python - "$BOLT_TIMEOUT_S" <<'EOF'
import logging, os, sys, time
from neo4j import GraphDatabase
logging.getLogger("neo4j").setLevel(logging.CRITICAL)  # no retry noise while Neo4j boots
deadline = time.monotonic() + float(sys.argv[1])
auth = (os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"])
while True:
    try:
        with GraphDatabase.driver(os.environ["NEO4J_URI"], auth=auth) as driver:
            count = driver.execute_query("MATCH (n) RETURN count(n) AS n").records[0]["n"]
        print(f"[entrypoint] Neo4j ready: {count} nodes", flush=True)
        break
    except Exception as error:
        if time.monotonic() > deadline:
            sys.exit(f"[entrypoint] Neo4j not ready after {sys.argv[1]} s: {error}")
        time.sleep(2)
EOF
}

cd "${APP_DIR}"
write_conf

if ! python -m space.load_graph; then
  log "WARNING: no graph loaded; graph questions will fail until the dump is available"
fi
if [[ "${1:-}" == "prepare" ]]; then
  exit 0
fi

if [[ -z "${NEO4J_PASSWORD:-}" ]]; then
  NEO4J_PASSWORD="$(python -c 'import secrets; print(secrets.token_urlsafe(24))')"
  log "NEO4J_PASSWORD not set: using a random password for this run"
fi
export NEO4J_PASSWORD NEO4J_USER="${NEO4J_USER:-neo4j}" NEO4J_URI="${NEO4J_URI:-bolt://127.0.0.1:7687}"
if [[ ! -d "${NEO4J_DATA_DIR}/databases/system" ]]; then
  neo4j-admin dbms set-initial-password "${NEO4J_PASSWORD}" > /dev/null
fi

log "starting Neo4j"
neo4j console > "${NEO4J_ROOT}/logs/console.log" 2>&1 &
NEO4J_PID=$!
trap 'kill -TERM "${NEO4J_PID}" "${APP_PID:-}" 2>/dev/null || true' TERM INT

if ! wait_for_bolt; then
  tail -n 40 "${NEO4J_ROOT}/logs/console.log" || true
  exit 1
fi

log "starting the Gradio app on port ${GRADIO_SERVER_PORT:-7860}"
python -m space.app &
APP_PID=$!

set +e
wait -n "${NEO4J_PID}" "${APP_PID}"
STATUS=$?
log "a process exited (status ${STATUS}); stopping"
tail -n 20 "${NEO4J_ROOT}/logs/console.log" || true
kill -TERM "${NEO4J_PID}" "${APP_PID}" 2>/dev/null
wait
exit "${STATUS}"
